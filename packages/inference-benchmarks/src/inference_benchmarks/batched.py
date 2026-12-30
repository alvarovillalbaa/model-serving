"""Capture and pair closed-loop groups of buffered JSONL chats."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import perf_counter_ns

from . import capture as transport
from . import stream_events
from .matched import _digest, _read, _teardown
from .metrics import _distribution, _require_count, _require_fields, _require_identifier


WORKLOAD_SCHEMA = "inference-benchmarks.jsonl-batch-workload/v1"
CAPTURE_SCHEMA = "inference-benchmarks.jsonl-batch-capture/v2"
_LEGACY_CAPTURE_SCHEMA = "inference-benchmarks.jsonl-batch-capture/v1"
REPORT_SCHEMA = "inference-benchmarks.matched-batch-comparison/v1"
_BATCH_RESPONSE = "model-serving.jsonl-batch-response/v1"
_PROFILES = {"serial": transport._PORTABLE_BUFFERED, "batch": transport._PORTABLE_BATCH}


def _cohorts(workload):
    warmup = workload["warmup"]
    return ([{"id": "#warmup", "requests": warmup}] if warmup is not None else []) + workload["groups"]


def _commands(cohort, mode):
    group, requests = cohort["id"], cohort["requests"]
    if mode == "batch":
        return [({"id": group, "operation": "chat_batch", "request": requests}, requests, _BATCH_RESPONSE)]
    return [({"id": f"{group}/{i}", "operation": "chat", "request": request}, [request], transport._RESPONSE)
            for i, request in enumerate(requests)]


def _validate_workload(workload):
    fields = {"schema", "workload_id", "model_sha256", "tokenizer_sha256", "eos_token_id",
              "timeout_ms", "warmup", "groups"}
    if type(workload) is dict and "startup_timeout_ms" in workload:
        fields.add("startup_timeout_ms")
    _require_fields(workload, fields, "batch workload")
    if workload["schema"] != WORKLOAD_SCHEMA:
        raise ValueError("expected a supported batch workload")
    _require_identifier(workload["workload_id"], "workload ID")
    if not all(transport._hex(workload[k]) for k in ("model_sha256", "tokenizer_sha256")):
        raise ValueError("batch workload requires model and tokenizer pins")
    _require_count(workload["eos_token_id"], "end token ID")
    startup = transport._startup_budget(workload)
    if type(workload["groups"]) is not list or not 1 <= len(workload["groups"]) <= 32:
        raise ValueError("expected 1 to 32 measured groups")
    seen = set()
    count = 0
    for cohort in _cohorts(workload):
        _require_fields(cohort, {"id", "requests"}, "batch group")
        group = cohort["id"]
        generated_warmup = not seen and workload["warmup"] is not None and group == "#warmup"
        if (type(group) is not str or not (generated_warmup or re.fullmatch(r"[A-Za-z0-9._-]{1,64}", group))
                or group in seen):
            raise ValueError("invalid or repeated group ID")
        seen.add(group)
        requests = cohort["requests"]
        if type(requests) is not list or not 1 <= len(requests) <= 4 or any(
                type(request) is not dict or request.get("stream", False) is not False for request in requests):
            raise ValueError("expected 1 to 4 buffered chat requests per group")
        for mode in _PROFILES:
            if any(len(transport._json(command)) > transport._MAX_FRAME for command, _, _ in _commands(cohort, mode)):
                raise ValueError("group exceeds a JSONL command frame")
        count += len(requests)
    if count > 128:
        raise ValueError("workload exceeds 128 items including warm-up")
    return startup


def _ready(ready, workload, mode):
    if mode not in ("serial", "batch") or type(ready) is not dict or ready.get("profile") != _PROFILES[mode]:
        raise ValueError("worker does not advertise the selected batch or serial profile")
    if (ready.get("schema") != transport._READY or ready.get("status") != "ready"
            or any(ready.get(key) != workload[key] for key in ("model_sha256", "tokenizer_sha256"))
            or not transport._hex(ready.get("backend_sha256"))):
        raise ValueError("worker readiness differs from the pinned artifact or backend identity")
    _require_identifier(ready.get("server_id"), "server ID")
    fields = {"profile", "model_sha256", "tokenizer_sha256", "backend_sha256"}
    for key in ("context_tokens", "max_output_tokens", "max_requests"):
        _require_count(ready.get(key), key)
        if ready[key] < 1:
            raise ValueError("worker capabilities must be positive")
        fields.add(key)
    cohorts = _cohorts(workload)
    if ready["max_requests"] < sum(len(cohort["requests"]) for cohort in cohorts):
        raise ValueError("worker item budget is smaller than the entire workload")
    if mode == "batch":
        cap = ready.get("max_batch_items")
        if type(cap) is not int or not max(len(cohort["requests"]) for cohort in cohorts) <= cap <= 4:
            raise ValueError("worker batch limit does not cover the workload")
        fields.add("max_batch_items")
    if ready.get("target_id") != _digest({field: ready[field] for field in fields}):
        raise ValueError("worker target ID does not bind readiness capabilities")


def capture_groups(workload, argv, *, mode):
    """Capture once on one worker; each group waits for the preceding one to finish."""
    workload = transport._loads(transport._json(workload))
    startup = _validate_workload(workload)
    if not argv or mode not in ("serial", "batch"):
        raise ValueError("select serial or batch and supply a worker argument vector")
    worker = transport._Worker(argv, workload["timeout_ms"], startup_timeout_ms=startup)
    groups = []
    available = True
    try:
        _ready(worker.ready, workload, mode)
        for cohort in _cohorts(workload):
            raw = []
            groups.append({"id": cohort["id"], "offered_ns": perf_counter_ns(), "transactions": raw})
            if not available:
                continue
            for command, _, schema in _commands(cohort, mode):
                transaction = {"started_ns": perf_counter_ns()}
                try:
                    response, received_ns = worker.exchange_observed(command, response_schema=schema,
                                                                    started_ns=transaction["started_ns"])
                    transaction.update(response=response, response_received_ns=received_ns)
                except (OSError, ValueError) as exc:
                    transaction["transport_error"] = {"outcome": "timeout" if isinstance(exc, TimeoutError) else "error",
                                                      "message": str(exc)}
                    available = False
                transaction["finished_ns"] = perf_counter_ns()
                raw.append(transaction)
                if not available:
                    worker._abort()
                    break
    finally:
        worker.close()
    envelope = {"schema": CAPTURE_SCHEMA, "workload_sha256": _digest(workload), "mode": mode,
                "ready": worker.ready, "groups": groups, "teardown": {"server_id": worker.ready["server_id"],
                    "forced": worker.forced, "exit_code": worker.process.returncode, "stop": worker.stop}}
    _project(workload, envelope, envelope["workload_sha256"])
    return envelope


def _completion(data, request, ready, eos, replay_completion):
    _require_fields(data, {"object", "model", "choices", "usage", "token_ids"}, "batch item completion")
    choices = data["choices"]
    if (not stream_events._matches_completion_identity(data, request, ready)
            or type(choices) is not list or len(choices) != 1):
        raise ValueError("completion model or choice count differs")
    choice = choices[0]
    _require_fields(choice, {"index", "message", "finish_reason"}, "choice")
    message = choice["message"]
    _require_fields(message, {"role", "content"}, "assistant message")
    if type(choice["index"]) is not int or choice["index"] != 0 or message["role"] != "assistant" or type(message["content"]) is not str:
        raise ValueError("completion assistant identity differs")
    ids, limit = data["token_ids"], request.get("max_tokens")
    if (type(limit) is not int or not 1 <= limit <= ready["max_output_tokens"]
            or type(ids) is not list or not 1 <= len(ids) <= limit):
        raise ValueError("completion exceeds its declared token limit")
    for token in ids:
        _require_count(token, "completion token ID")
    if (eos in ids[:-1] or choice["finish_reason"] != ("stop" if ids[-1] == eos else "length")
            or (ids[-1] != eos and len(ids) != limit)):
        raise ValueError("completion token IDs or finish reason disagree with the declared stop rule")
    usage = data["usage"]
    _require_fields(usage, {"prompt_tokens", "completion_tokens", "total_tokens"}, "completion usage")
    for field, value in usage.items():
        _require_count(value, field)
    prompt = usage["prompt_tokens"]
    if not 1 <= prompt <= ready["context_tokens"] - limit or (usage["completion_tokens"], usage["total_tokens"]) != (
            len(ids), prompt + len(ids)):
        raise ValueError("completion usage or model context differs")
    if replay_completion is not None:
        try:
            packed_count, decoded = replay_completion(request, tuple(ids), ready["context_tokens"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"could not replay buffered completion: {exc}") from exc
        if type(packed_count) is not int or packed_count != prompt:
            raise ValueError("buffered prompt count differs from the replayed request")
        if type(decoded) is not str or decoded != message["content"]:
            raise ValueError("buffered text differs from the replayed token IDs")
    return data


def _response(response, requests, ready, eos, mode, replay_completion):
    keys = {"schema", "id", "server_id", "outcome"}
    if response["outcome"] == "error":
        _require_fields(response, keys | {"error"}, "error response")
        _require_fields(response["error"], {"code", "message"}, "typed worker error")
        if not all(type(value) is str and value for value in response["error"].values()):
            raise ValueError("worker error must contain a code and message")
        return ["error"] * len(requests), []
    _require_fields(response, keys | {"data"}, "success response")
    data = response["data"]
    if type(data) is not dict or "timing" not in data:
        raise ValueError("response lacks buffered timing")
    timing = data["timing"]
    _require_fields(timing, {"execution_ns", "first_token_ns"}, "buffered timing")
    _require_count(timing["execution_ns"], "worker execution time")
    if timing["first_token_ns"] is not None:
        raise ValueError("buffered response cannot provide first-token timing")
    if mode == "batch":
        _require_fields(data, {"items", "timing"}, "batch response data")
        items = data["items"]
    else:
        items = [{key: value for key, value in data.items() if key != "timing"}]
    if type(items) is not list or len(items) != len(requests):
        raise ValueError("response item count differs from the ordered workload")
    return ["success"] * len(items), [_completion(item, request, ready, eos, replay_completion)
                                      for item, request in zip(items, requests, strict=True)]


def _project(workload, envelope, pin, replay_completion=None):
    _require_fields(envelope, {"schema", "workload_sha256", "mode", "ready", "groups", "teardown"}, "batch capture")
    capture_schema = envelope["schema"]
    if capture_schema not in (CAPTURE_SCHEMA, _LEGACY_CAPTURE_SCHEMA) or envelope["workload_sha256"] != pin:
        raise ValueError("capture differs from the complete pinned workload")
    ready, mode = envelope["ready"], envelope["mode"]
    _ready(ready, workload, mode)
    cohorts, records = _cohorts(workload), envelope["groups"]
    if type(records) is not list or len(records) != len(cohorts):
        raise ValueError("recorded group inventory differs from the workload")
    previous = 0
    aborted = False
    output = {}
    for cohort, record in zip(cohorts, records, strict=True):
        _require_fields(record, {"id", "offered_ns", "transactions"}, "recorded group")
        offered, transactions = record["offered_ns"], record["transactions"]
        _require_count(offered, "offered time")
        commands = _commands(cohort, mode)
        if record["id"] != cohort["id"] or offered < previous or type(transactions) is not list or len(transactions) > len(commands):
            raise ValueError("recorded group identity, transaction count or offer time differs")
        previous = offered
        outcomes, signatures, latencies = [], [], []
        for txn, (command, requests, schema) in zip(transactions, commands):
            if aborted or type(txn) is not dict:
                raise ValueError("unexpected transaction after a transport failure")
            is_failure = "transport_error" in txn
            fields = {"started_ns", "finished_ns", "transport_error" if is_failure else "response"}
            has_decoded_time = not is_failure and capture_schema == CAPTURE_SCHEMA
            if has_decoded_time:
                fields.add("response_received_ns")
            _require_fields(txn, fields, "transaction")
            start, end = txn["started_ns"], txn["finished_ns"]
            _require_count(start, "started time")
            _require_count(end, "finished time")
            if not previous <= start < end:
                raise ValueError("client transaction times overlap or run backwards")
            previous = end
            deadline = (transport._deadline(workload["timeout_ms"], started_ns=start)
                        if capture_schema == CAPTURE_SCHEMA else None)
            if is_failure:
                failure = txn["transport_error"]
                _require_fields(failure, {"outcome", "message"}, "transport failure")
                if failure["outcome"] not in ("timeout", "error") or type(failure["message"]) is not str:
                    raise ValueError("invalid transport failure")
                if failure["outcome"] == "timeout":
                    transport._check_timeout_finish(end, deadline, "buffered")
                outcomes.extend([failure["outcome"]] * len(requests))
                aborted = True
            else:
                if has_decoded_time:
                    received = txn["response_received_ns"]
                    _require_count(received, "response received time")
                    if not start <= received <= end:
                        raise ValueError("response received time is outside the recorded batch interval")
                    if received >= deadline:
                        raise ValueError("response received time is at or after the batch deadline")
                response = txn["response"]
                transport._check_response(response, command["id"], ready["server_id"], schema)
                lane_outcomes, completed = _response(response, requests, ready, workload["eos_token_id"], mode,
                                                     replay_completion)
                transport._verify_replayed_frame_size(response, "recorded response")
                signatures.extend(completed)
                latencies.extend([end - offered] * len(completed))
                outcomes.extend(lane_outcomes)
        if not aborted and len(transactions) != len(commands):
            raise ValueError("group omitted transactions without a transport failure")
        outcomes.extend(["not_dispatched"] * (len(cohort["requests"]) - len(outcomes)))
        output[cohort["id"]] = (outcomes, signatures, latencies)
    server = ready["server_id"]
    clean = _teardown([envelope["teardown"]], {server: ready}, {server} if aborted else set())
    warmup = output.pop("#warmup", ([], [], []))[0]
    identity = {key: ready[key] for key in ("backend_sha256", "context_tokens", "max_output_tokens", "max_requests")}
    info = {"mode": mode, "target_id": ready["target_id"], "clean_shutdown": bool(clean), "warmup_outcomes": warmup,
            "capture_sha256": _digest(envelope), "outcomes": dict(Counter(value for row in output.values() for value in row[0]))}
    return output, identity, info


def compare_group_captures(workload, reference, candidate, *, replay_completion=None):
    """Pair complete equal-output groups, retaining rejected or incomplete groups as coverage."""
    _validate_workload(workload)
    if replay_completion is not None and not callable(replay_completion):
        raise ValueError("provide a completion replayer")
    pin = _digest(workload)
    left, left_identity, left_info = _project(workload, reference, pin, replay_completion)
    right, right_identity, right_info = _project(workload, candidate, pin, replay_completion)
    if left_identity != right_identity:
        raise ValueError("worker backend or limits differ between sides")
    pairs = []
    samples = []
    coverage = dict.fromkeys(("matched", "different_output", "non_success"), 0)
    for group, (a_outcomes, a_outputs, a_times) in left.items():
        b_outcomes, b_outputs, b_times = right[group]
        pair = {"id": group, "reference_outcomes": a_outcomes, "candidate_outcomes": b_outcomes}
        if any(value != "success" for value in (*a_outcomes, *b_outcomes)):
            status = "non_success"
        elif a_outputs != b_outputs:
            status = "different_output"
        else:
            status = "matched"
            a_done, b_done = a_times[-1], b_times[-1]
            samples.append((a_done, b_done))
            pair["group_completion_ns"] = {"reference": a_done, "candidate": b_done, "candidate_minus_reference": b_done - a_done}
            pair["item_completion_ns"] = {"reference": a_times, "candidate": b_times}
        pairs.append({**pair, "status": status})
        coverage[status] += 1
    return {"schema": REPORT_SCHEMA, "workload_sha256": pin, "reference": left_info, "candidate": right_info,
            "coverage": coverage, "groups": pairs, "group_completion_ns": {
                "reference": _distribution(a for a, _ in samples), "candidate": _distribution(b for _, b in samples),
                "candidate_minus_reference": _distribution(b - a for a, b in samples)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    acquire = actions.add_parser("capture")
    acquire.add_argument("mode", choices=tuple(_PROFILES))
    acquire.add_argument("workload", type=Path)
    acquire.add_argument("worker", nargs=argparse.REMAINDER)
    compare = actions.add_parser("compare")
    compare.add_argument("workload", type=Path)
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        workload = _read(args.workload, 1024 * 1024)
        if args.action == "capture":
            worker = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
            result = capture_groups(workload, worker, mode=args.mode)
        else:
            result = compare_group_captures(workload, _read(args.reference, 4 * 1024 * 1024),
                                            _read(args.candidate, 4 * 1024 * 1024))
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        print(f"inference-benchmarks.batched: {exc}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(transport._json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
