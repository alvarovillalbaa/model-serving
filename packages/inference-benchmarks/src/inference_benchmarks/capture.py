"""Capture a bounded open-loop workload against caller-selected JSONL subprocesses."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
from time import perf_counter_ns, sleep

from .metrics import LEDGER_SCHEMA, _require_count, summarize_ledger
from . import stream_events

_MAX_FRAME = 8192
_READY = "model-serving.jsonl-ready/v1"
_RESPONSE = "model-serving.jsonl-response/v1"
_WORKLOAD = "inference-benchmarks.jsonl-workload/v1"
_STREAM_WORKLOAD = "inference-benchmarks.jsonl-stream-workload/v2"
_PORTABLE_BUFFERED = "portable-cpu-jsonl/v1"
_PORTABLE_STREAM = "portable-cpu-jsonl-stream/v2"
_PORTABLE_BATCH = "portable-cpu-jsonl-batch/v1"


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _verify_replayed_frame_size(frame, label):
    """Check the smallest JSONL encoding of a decoded, schema-validated reply."""
    compact = json.dumps(frame, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Escaped lone surrogates can survive JSON parsing and must remain escaped.
    if len(compact.encode("utf-8", errors="backslashreplace")) + 1 > _MAX_FRAME:
        raise ValueError(f"{label} exceeds JSONL frame byte limit")


def _loads(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def invalid(_value):
        raise ValueError("nonfinite JSON number")

    try:
        return json.loads(raw.decode(), object_pairs_hook=unique, parse_constant=invalid)
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid UTF-8 JSON frame") from error


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _verify_portable_target(ready):
    profile = ready.get("profile")
    if profile not in (_PORTABLE_BUFFERED, _PORTABLE_STREAM):
        return
    fields = {"profile", "model_sha256", "tokenizer_sha256", "backend_sha256",
              "context_tokens", "max_output_tokens", "max_requests"}
    if profile == _PORTABLE_STREAM:
        stream_events.validate_ready(ready)
        fields.update(("stream_protocol", "eos_token_id"))
    for field in ("model_sha256", "tokenizer_sha256", "backend_sha256"):
        if not _hex(ready.get(field)):
            raise ValueError(f"invalid portable worker {field}")
    for field in ("context_tokens", "max_output_tokens", "max_requests"):
        _require_count(ready.get(field), f"portable worker {field}")
        if ready[field] == 0:
            raise ValueError(f"invalid portable worker {field}")
    identity = {key: ready[key] for key in fields}
    if ready["target_id"] != sha256(_json(identity)).hexdigest():
        raise ValueError("portable worker target ID does not bind its advertised readiness")


def _deadline(timeout_ms, *, started_ns=None):
    start = perf_counter_ns() if started_ns is None else started_ns
    return start + timeout_ms * 1_000_000


def _wait_for(fd, deadline, *, reading):
    read_fds, write_fds = ([fd], []) if reading else ([], [fd])
    while (remaining := deadline - perf_counter_ns()) > 0:
        readers, writers, _ = select.select(read_fds, write_fds, [], remaining / 1e9)
        if readers or writers:
            return
    raise TimeoutError("JSONL worker deadline expired")


def _check_timeout_finish(finished, deadline, label):
    if deadline is not None and finished < deadline:
        raise ValueError(f"{label} timeout precedes its deadline")


def _check_response(response, request_id, server_id, schema):
    if (type(response) is not dict or response.get("schema") != schema
            or response.get("id") != request_id or response.get("server_id") != server_id
            or response.get("outcome") not in ("success", "error")):
        raise ValueError("worker response identity or outcome mismatch")


class _Worker:
    def __init__(self, argv, timeout_ms, *, startup_timeout_ms):
        self.timeout_ms = timeout_ms
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.pending = bytearray()
        self.stop = None
        self.forced = False
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            try:
                self.ready, _ = self._receive(_deadline(startup_timeout_ms))
            except TimeoutError as error:
                raise TimeoutError("JSONL worker readiness deadline expired") from error
            if (type(self.ready) is not dict or self.ready.get("schema") != _READY
                    or self.ready.get("status") != "ready" or not _hex(self.ready.get("target_id"))
                    or not _hex(self.ready.get("model_sha256"))
                    or not isinstance(self.ready.get("server_id"), str) or not self.ready["server_id"]):
                raise ValueError("invalid worker readiness frame")
            _verify_portable_target(self.ready)
        except BaseException:
            self._abort()
            self.process.stdin.close()
            self.process.stdout.close()
            raise

    def _receive(self, deadline):
        fd = self.process.stdout.fileno()
        while True:
            end = self.pending.find(b"\n")
            if end >= 0:
                raw = bytes(self.pending[:end])
                del self.pending[:end + 1]
                frame = _loads(raw)
                received_ns = perf_counter_ns()
                if received_ns >= deadline:
                    raise TimeoutError("JSONL worker deadline expired")
                return frame, received_ns
            if len(self.pending) >= _MAX_FRAME:
                raise ValueError("worker frame exceeds byte limit")
            _wait_for(fd, deadline, reading=True)
            chunk = os.read(fd, _MAX_FRAME - len(self.pending))
            if not chunk:
                raise OSError("worker closed its response pipe")
            self.pending.extend(chunk)

    def _send(self, frame, deadline):
        fd = self.process.stdin.fileno()
        raw = memoryview(_json(frame))
        while raw:
            _wait_for(fd, deadline, reading=False)
            raw = raw[os.write(fd, raw):]

    def exchange(self, frame, *, response_schema=_RESPONSE):
        response, _ = self.exchange_observed(frame, response_schema=response_schema)
        return response

    def exchange_observed(self, frame, *, response_schema=_RESPONSE, started_ns=None):
        deadline = _deadline(self.timeout_ms, started_ns=started_ns)
        self._send(frame, deadline)
        response, received_ns = self._receive(deadline)
        _check_response(response, frame["id"], self.ready["server_id"], response_schema)
        return response, received_ns

    def _abort(self):
        if self.process.poll() is not None:
            return
        self.forced = True
        self.process.terminate()
        try:
            self.process.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=1)

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.stop = self.exchange({"id": "#stop", "operation": "stop"})
                    self.process.wait(timeout=0.3)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self._abort()
        finally:
            self.process.stdin.close()
            self.process.stdout.close()


def _startup_budget(workload):
    timeout = workload["timeout_ms"]
    startup = workload.get("startup_timeout_ms", timeout)
    for field, value, maximum in (("timeout_ms", timeout, 5000), ("startup_timeout_ms", startup, 30_000)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{field} must be an integer from 1 to {maximum}")
    return startup


def _validate(workload):
    expected = {"schema", "workload_id", "expected_model_sha256", "workers",
                "timeout_ms", "warmup", "requests"}
    if (type(workload) is not dict or set(workload) - {"startup_timeout_ms"} != expected
            or workload["schema"] not in (_WORKLOAD, _STREAM_WORKLOAD)):
        raise ValueError("expected a supported JSONL workload object")
    streaming = workload["schema"] == _STREAM_WORKLOAD
    if (type(workload["workload_id"]) is not str or not workload["workload_id"].strip()
            or workload["workload_id"] != workload["workload_id"].strip()
            or not _hex(workload["expected_model_sha256"])):
        raise ValueError("workload and expected model identities are required")
    if type(workload["workers"]) is not int or not 1 <= workload["workers"] <= 4:
        raise ValueError("workers must be an integer from 1 to 4")
    startup = _startup_budget(workload)
    requests = workload["requests"]
    if type(requests) is not list or not 1 <= len(requests) <= 64:
        raise ValueError("expected 1 to 64 measured requests")
    seen = set()

    def valid_payload(request_id, payload):
        frame = {"id": request_id, "operation": "chat", "request": payload}
        if type(payload) is not dict or len(_json(frame)) > _MAX_FRAME:
            raise ValueError("chat request must fit in one JSONL frame")
        if streaming and payload.get("stream") is not True:
            raise ValueError("stream workloads require stream=true on every chat")

    if workload["warmup"] is not None:
        valid_payload("#warmup/0", workload["warmup"])
    for row in requests:
        if type(row) is not dict or set(row) != {"request_id", "offset_ns", "request"}:
            raise ValueError("invalid scheduled request fields")
        request_id, offset = row["request_id"], row["offset_ns"]
        if type(request_id) is not str or re.fullmatch("[A-Za-z0-9._-]{1,64}", request_id) is None or request_id in seen:
            raise ValueError("invalid or repeated request_id")
        seen.add(request_id)
        if type(offset) is not int or not 0 <= offset <= 1_000_000_000:
            raise ValueError("offset_ns must lie within one second")
        valid_payload(request_id, row["request"])
    return startup


def _initial_row(request_id, phase, offered):
    return {"request_id": request_id, "phase": phase, "offered_ns": offered, "started_ns": None,
            "finished_ns": None, "outcome": "not_dispatched", "output_tokens": None, "first_token_ns": None}


def _observe(worker, row, payload, streaming):
    row["started_ns"] = perf_counter_ns()
    observation = {"server_id": worker.ready["server_id"]}
    command = {"id": row["request_id"], "operation": "chat", "request": payload}
    try:
        if streaming:
            deadline = _deadline(worker.timeout_ms, started_ns=row["started_ns"])
            stream_events.observe(worker, command, row, observation, deadline)
        else:
            response = worker.exchange(command)
            observation["response"] = response
            row["outcome"] = response["outcome"]
            if row["outcome"] == "success":
                data = response.get("data")
                if (worker.ready.get("profile") in (_PORTABLE_BUFFERED, _PORTABLE_STREAM, _PORTABLE_BATCH)
                        and not stream_events._matches_completion_identity(data, payload, worker.ready)):
                    raise ValueError("portable buffered completion identity differs from the request or readiness")
                usage = data.get("usage") if type(data) is dict else None
                tokens = usage.get("completion_tokens") if type(usage) is dict else None
                if type(tokens) is not int or not 0 <= tokens < 2**63:
                    raise ValueError("worker omitted a valid completion token count")
                if "token_ids" in data:
                    token_ids = data["token_ids"]
                    if type(token_ids) is not list or len(token_ids) != tokens:
                        raise ValueError("worker completion token IDs differ from reported usage")
                    for token in token_ids:
                        _require_count(token, "worker completion token ID")
                row["output_tokens"] = tokens
    except (OSError, ValueError) as error:
        row["outcome"] = "timeout" if isinstance(error, TimeoutError) else "error"
        observation["transport_error"] = str(error)
        row["finished_ns"] = perf_counter_ns()
        worker._abort()
    else:
        row["finished_ns"] = perf_counter_ns()
    return row, observation


def capture(workload, argv):
    """Execute one bounded workload and return a closed ledger plus raw observations."""
    startup = _validate(workload)
    streaming = workload["schema"] == _STREAM_WORKLOAD
    if not argv:
        raise ValueError("supply an explicit worker argument vector")
    endpoints, ready, rows, observed = [], [], [], {}
    with ExitStack() as stack:
        for _ in range(workload["workers"]):
            worker = _Worker(argv, workload["timeout_ms"], startup_timeout_ms=startup)
            stack.callback(worker.close)
            endpoints.append(worker)
            ready.append(worker.ready)
            if worker.ready["model_sha256"] != workload["expected_model_sha256"]:
                raise ValueError("loaded worker model differs from the workload pin")
            if streaming:
                stream_events.validate_ready(worker.ready)
            if len({item["target_id"] for item in ready}) != 1 or len({item["server_id"] for item in ready}) != len(ready):
                raise ValueError("workers must share one target and have distinct server identities")
        with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
            if workload["warmup"] is not None:
                for index, worker in enumerate(endpoints):
                    row = _initial_row(f"#warmup/{index}", "warmup", perf_counter_ns())
                    row, evidence = _observe(worker, row, workload["warmup"], streaming)
                    rows.append(row)
                    observed[row["request_id"]] = evidence
            start = perf_counter_ns()
            pending = {}
            for offset, group in groupby(sorted(workload["requests"], key=lambda r: r["offset_ns"]),
                                          key=lambda r: r["offset_ns"]):
                wait = (start + offset - perf_counter_ns()) / 1e9
                if wait > 0:
                    sleep(wait)
                for worker, future in list(pending.items()):
                    if future.done():
                        row, evidence = future.result()
                        observed[row["request_id"]] = evidence
                        del pending[worker]
                # Sample the idle workers before admitting this simultaneous arrival group.
                available = iter([worker for worker in endpoints
                                  if worker not in pending and worker.process.poll() is None])
                offered = perf_counter_ns()
                for request in group:
                    row = _initial_row(request["request_id"], "measurement", offered)
                    rows.append(row)
                    worker = next(available, None)
                    if worker is not None:
                        pending[worker] = pool.submit(_observe, worker, row, request["request"], streaming)
            for future in pending.values():
                row, evidence = future.result()
                observed[row["request_id"]] = evidence
            end = perf_counter_ns()
    ledger = {"schema": LEDGER_SCHEMA, "target_id": ready[0]["target_id"], "workload_id": workload["workload_id"],
              "token_count_rule": ("client-validated-token-events/v2" if streaming else
                                   "worker-reported-completion-tokens/v1"),
              "window": {"start_ns": start, "end_ns": end}, "requests": rows}
    return {"schema": ("inference-benchmarks.jsonl-stream-capture/v2" if streaming else
                       "inference-benchmarks.jsonl-capture/v1"), "ledger": ledger,
            "summary": summarize_ledger(ledger), "workers": ready, "observations": observed,
            "teardown": [{"server_id": worker.ready["server_id"], "forced": worker.forced,
                          "exit_code": worker.process.returncode, "stop": worker.stop} for worker in endpoints]}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 3 or args[1] != "--":
        print("usage: python -m inference_benchmarks.capture WORKLOAD.json -- WORKER [ARGS...]", file=sys.stderr)
        return 2
    try:
        with Path(args[0]).open("rb") as handle:
            raw = handle.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("workload file exceeds 1 MiB")
        report = capture(_loads(raw), args[2:])
    except (OSError, ValueError) as error:
        print(f"inference-benchmarks: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
