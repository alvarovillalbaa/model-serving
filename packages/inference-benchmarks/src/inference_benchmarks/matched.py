"""Pair streamed inference measurements by workload, request and output."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

from . import capture as transport, stream_events
from .metrics import _distribution, _require_count, _require_fields, summarize_ledger

CAPTURE_SCHEMA = "inference-benchmarks.pinned-stream-capture/v2"
_LEGACY_CAPTURE_SCHEMA = "inference-benchmarks.pinned-stream-capture/v1"
REPORT_SCHEMA = "inference-benchmarks.matched-stream-comparison/v1"
_STREAM_REPORT = "inference-benchmarks.jsonl-stream-capture/v2"
_TOKEN_RULE = "client-validated-token-events/v2"
_CAPTURE_LIMIT = 16 * 1024 * 1024
_METRICS = ("completion", "first_token", "first_to_last_token")


def _digest(value):
    return sha256(transport._json(value)).hexdigest()


def _workload(workload):
    transport._validate(workload)
    if workload["schema"] != transport._STREAM_WORKLOAD:
        raise ValueError("matched measurements require a v2 stream workload")


def capture_pinned_stream(workload, argv):
    """Preserve the canonical workload identity with the ordinary stream capture."""
    frozen = transport._loads(transport._json(workload))
    _workload(frozen)
    return {"schema": CAPTURE_SCHEMA, "workload_sha256": _digest(frozen),
            "capture": transport.capture(frozen, argv)}


def _when(value, low, high, label, deadline):
    _require_count(value, label)
    if not low <= value <= high:
        raise ValueError(f"{label} is outside the recorded stream interval")
    if deadline is not None and value >= deadline:
        raise ValueError(f"{label} is at or after the stream deadline")


def _stream(row, observed, request, ready, timeout_ms, new_text_decoder):
    request_id, server_id = row["request_id"], ready["server_id"]
    terminal = "response" in observed
    fields = {"server_id", "token_events", "first_text_ns"}
    fields |= {"response", "terminal_received_ns"} if terminal else {"transport_error"}
    _require_fields(observed, fields, "stream observation")
    events = observed["token_events"]
    if observed["server_id"] != server_id or type(events) is not list or len(events) > ready["max_output_tokens"]:
        raise ValueError("stream observation identity or event count differs")
    requested = request.get("max_tokens")
    limit = ready["max_output_tokens"]
    if type(requested) is int and 1 <= requested <= limit:
        limit = requested
    started, finished = row["started_ns"], row["finished_ns"]
    deadline = None if timeout_ms is None else transport._deadline(timeout_ms, started_ns=started)
    previous = started
    ids, text, first_text, ended = [], [], None, False
    for entry in events:
        _require_fields(entry, {"received_ns", "frame"}, "received token")
        timestamp, frame = entry["received_ns"], entry["frame"]
        _when(timestamp, previous, finished, "token arrival", deadline)
        stream_events._frame_identity(frame, request_id, server_id)
        stream_events._token(frame, len(ids), ended, limit, ready["eos_token_id"])
        transport._verify_replayed_frame_size(frame, "recorded token frame")
        ids.append(frame["token_id"])
        text.append(frame["text_delta"])
        ended = frame["eos"]
        if text[-1] and first_text is None:
            first_text = timestamp
        previous = timestamp
    first = events[0]["received_ns"] if events else None
    count = len(ids) if events or terminal else None
    if observed["first_text_ns"] is not None:
        _require_count(observed["first_text_ns"], "first text time")
    if (first, count, first_text) != (row["first_token_ns"], row["output_tokens"], observed["first_text_ns"]):
        raise ValueError("ledger or first-text counts differ from actual stream observations")
    if terminal:
        frame = observed["response"]
        _when(observed["terminal_received_ns"], previous, finished, "terminal arrival", deadline)
        stream_events._frame_identity(frame, request_id, server_id)
        if frame.get("event") != "terminal" or frame.get("outcome") != row["outcome"]:
            raise ValueError("terminal outcome differs from the ledger")
        stream_events._terminal(frame, ids, text, ended, request, ready)
        transport._verify_replayed_frame_size(frame, "recorded terminal frame")
    elif row["outcome"] not in ("error", "timeout") or type(observed["transport_error"]) is not str:
        raise ValueError("missing valid stream terminal or transport error")
    elif row["outcome"] == "timeout":
        transport._check_timeout_finish(finished, deadline, "stream")
    success = row["outcome"] == "success"
    if new_text_decoder is not None:
        try:
            stream_events.verify_text(events, success=success, new_decoder=new_text_decoder)
        except ValueError as error:
            raise ValueError(f"{request_id}: {error}") from error
    if not success:
        return None
    signature = (ids, text, ended, frame["data"]["usage"])
    return signature, (finished - started, first - started, previous - first if len(events) > 1 else None)


def _ready(report, workload, expected_tokenizer):
    workers = report["workers"]
    if type(workers) is not list or len(workers) != workload["workers"]:
        raise ValueError("worker inventory differs from the workload")
    target = report["ledger"]["target_id"]
    known = {}
    for ready in workers:
        if (type(ready) is not dict or ready.get("schema") != transport._READY or ready.get("status") != "ready"
                or ready.get("model_sha256") != workload["expected_model_sha256"]
                or ready.get("tokenizer_sha256") != expected_tokenizer
                or ready.get("target_id") != target or not transport._hex(target)
                or not transport._hex(ready.get("backend_sha256"))):
            raise ValueError("worker readiness differs from the pinned target, model or tokenizer")
        stream_events.validate_ready(ready)
        transport._verify_portable_target(ready)
        if "context_tokens" not in ready:
            raise ValueError("matched workers must declare context_tokens")
        server = ready.get("server_id")
        if type(server) is not str or not server or server in known:
            raise ValueError("worker instance IDs must be distinct")
        known[server] = ready
    capabilities = {(row["eos_token_id"], row["max_output_tokens"], row["context_tokens"],
                     row["backend_sha256"]) for row in workers}
    if len(capabilities) != 1:
        raise ValueError("workers disagree on stream capabilities or backend identity")
    return known, next(iter(capabilities))


def _check_request_quota(ready, intervals):
    if ready.get("profile") != transport._PORTABLE_STREAM:
        return
    # Before quota, each preceding dispatch used one slot or retired the worker.
    for index, (row, evidence) in enumerate(intervals):
        exhausted = index >= ready["max_requests"]
        terminal = evidence.get("response")
        if terminal is None:
            # Without a decoded frame, the worker may have rejected the request
            # at quota or the command may never have reached it.
            consumed_slot = bool(evidence["token_events"])
        else:
            consumed_slot = terminal.get("error", {}).get("code") != "unavailable"
            if not consumed_slot and not exhausted:
                raise ValueError(f"{row['request_id']}: worker unavailable before its request quota was exhausted")
        if consumed_slot and exhausted:
            raise ValueError(f"{row['request_id']}: worker reported an attempt after its request quota was exhausted")


def _teardown(records, workers, retired):
    if type(records) is not list or len(records) != len(workers):
        raise ValueError("teardown inventory differs from the worker roster")
    seen = set()
    clean = 0
    for row in records:
        _require_fields(row, {"server_id", "forced", "exit_code", "stop"}, "teardown")
        server, stop = row["server_id"], row["stop"]
        if (type(server) is not str or server not in workers or server in seen
                or type(row["forced"]) is not bool or type(row["exit_code"]) is not int):
            raise ValueError("invalid worker teardown identity or exit")
        seen.add(server)
        if server in retired and stop is not None:
            raise ValueError("stop response after a worker transport failure")
        if stop is not None and (type(stop) is not dict or stop.get("schema") != transport._RESPONSE
                                 or stop.get("id") != "#stop" or stop.get("server_id") != server
                                 or stop.get("outcome") not in ("error", "success")):
            raise ValueError("stop response differs from its worker")
        if not row["forced"] and row["exit_code"] == 0 and stop is not None and stop["outcome"] == "success":
            data = stop.get("data")
            if type(data) is not dict or data.get("status") != "stopped":
                raise ValueError("successful stop lacks a stopped status")
            clean += 1
    return clean


def _project(envelope, workload, workload_sha256, expected_tokenizer, new_text_decoder):
    _require_fields(envelope, {"schema", "workload_sha256", "capture"}, "pinned capture")
    schema = envelope["schema"]
    if schema not in (CAPTURE_SCHEMA, _LEGACY_CAPTURE_SCHEMA) or envelope["workload_sha256"] != workload_sha256:
        raise ValueError("capture differs from the pinned workload")
    timeout_ms = workload["timeout_ms"] if schema == CAPTURE_SCHEMA else None
    report = envelope["capture"]
    _require_fields(report, {"schema", "ledger", "summary", "workers", "observations", "teardown"}, "capture")
    if report["schema"] != _STREAM_REPORT:
        raise ValueError("expected a v2 stream capture")
    ledger = report["ledger"]
    summary = summarize_ledger(ledger)
    if (ledger["workload_id"] != workload["workload_id"] or ledger["token_count_rule"] != _TOKEN_RULE
            or transport._json(report["summary"]) != transport._json(summary)):
        raise ValueError("ledger measurement rule, workload or supplied summary differs")
    workers, (eos, limit, context, backend) = _ready(report, workload, expected_tokenizer)
    measured = {row["request_id"]: row for row in workload["requests"]}
    warm = ({f"#warmup/{i}": server for i, server in enumerate(workers)}
            if workload["warmup"] is not None else {})
    rows = {row["request_id"]: row for row in ledger["requests"]}
    observed = report["observations"]
    if rows.keys() != measured.keys() | warm.keys() or type(observed) is not dict or observed.keys() != {
        key for key, row in rows.items() if row["outcome"] != "not_dispatched"
    }:
        raise ValueError("ledger or observation inventory differs from the workload")
    warmup_finished = None
    for key, assigned in warm.items():
        row, evidence = rows[key], observed.get(key)
        if row["phase"] != "warmup" or type(evidence) is not dict or evidence.get("server_id") != assigned:
            raise ValueError("warm-up must be dispatched to its assigned worker")
        if warmup_finished is not None and row["offered_ns"] < warmup_finished:
            raise ValueError("warm-ups must be offered in worker startup order")
        warmup_finished = row["finished_ns"]
    offered_by_offset = {}
    worker_ranks = {server: index for index, server in enumerate(workers)}
    last_rank_by_offset = {}
    success = {}
    intervals = {server: [] for server in workers}
    # A group takes one roster-ordered snapshot of idle workers. Dispatches
    # use the workload order, and any drops follow that dispatched prefix.
    for key in (*warm, *measured):
        row = rows[key]
        if key in warm:
            payload = workload["warmup"]
        else:
            if row["phase"] != "measurement":
                raise ValueError("measurement appeared in warm-up")
            offset = measured[key]["offset_ns"]
            if row["offered_ns"] < ledger["window"]["start_ns"] + offset:
                raise ValueError("ledger offers a request before its scheduled offset")
            if offered_by_offset.setdefault(offset, row["offered_ns"]) != row["offered_ns"]:
                raise ValueError("simultaneous workload group was split in the ledger")
            payload = measured[key]["request"]
        rank = len(workers)  # A dropped request ranks after every worker.
        if key in observed:
            evidence = observed[key]
            server = evidence.get("server_id") if type(evidence) is dict else None
            if type(server) is not str or server not in workers:
                raise ValueError("stream observation belongs to an unknown worker")
            rank = worker_ranks[server]
            result = _stream(row, evidence, payload, workers[server], timeout_ms, new_text_decoder)
            intervals[server].append((row, evidence))
            if result is not None and key in measured:
                success[key] = result
        if key in measured:
            if key in observed and rank <= last_rank_by_offset.get(offset, -1):
                raise ValueError("simultaneous dispatches must use the workload prefix and worker roster order")
            last_rank_by_offset[offset] = rank
    offered = [offered_by_offset[offset] for offset in sorted(offered_by_offset)]
    if any(left > right for left, right in zip(offered, offered[1:])):
        raise ValueError("ledger arrivals are out of the requested group order")
    retired = set()
    for server, ranges in intervals.items():
        ranges.sort(key=lambda entry: entry[0]["started_ns"])
        for (previous, evidence), (following, _) in zip(ranges, ranges[1:]):
            if previous["finished_ns"] > following["started_ns"]:
                raise ValueError("overlapping observations on a single JSONL worker")
            if "transport_error" in evidence:
                raise ValueError("dispatch after a worker transport failure")
            # The dispatcher snapshots idle workers before it records the group offer.
            if previous["finished_ns"] > following["offered_ns"]:
                raise ValueError("JSONL worker was busy at the next offer")
        _check_request_quota(workers[server], ranges)
        if ranges and "transport_error" in ranges[-1][1]:
            retired.add(server)
    clean = _teardown(report["teardown"], workers, retired)
    return rows, success, (eos, limit, context), {"target_id": ledger["target_id"], "backend_sha256": backend,
                                                  "counts": summary["counts"], "tokens": summary["tokens"],
                                                  "clean_shutdowns": clean,
                                                  "capture_sha256": _digest(envelope)}


def compare_stream_captures(workload, reference, candidate, *, expected_tokenizer_sha256, new_text_decoder=None):
    """Compare successful streams, optionally replaying deltas with the pinned tokenizer."""
    _workload(workload)
    if not transport._hex(expected_tokenizer_sha256):
        raise ValueError("an independent tokenizer digest is required")
    if new_text_decoder is not None and not callable(new_text_decoder):
        raise ValueError("provide a text decoder factory")
    workload_sha = _digest(workload)
    left, left_success, left_limits, left_info = _project(reference, workload, workload_sha, expected_tokenizer_sha256,
                                                         new_text_decoder)
    right, right_success, right_limits, right_info = _project(candidate, workload, workload_sha, expected_tokenizer_sha256,
                                                            new_text_decoder)
    if left_limits != right_limits:
        raise ValueError("the two targets have different stream capabilities")
    requests = []
    counts = dict.fromkeys(("matched", "different_output", "non_success"), 0)
    samples = {name: [] for name in _METRICS}
    for requested in workload["requests"]:
        key = requested["request_id"]
        pair = {"request_id": key, "reference_outcome": left[key]["outcome"], "candidate_outcome": right[key]["outcome"]}
        if key not in left_success or key not in right_success:
            status = "non_success"
        elif left_success[key][0] != right_success[key][0]:
            status = "different_output"
        else:
            status = "matched"
            latencies = {}
            for name, a, b in zip(_METRICS, left_success[key][1], right_success[key][1], strict=True):
                if a is not None and b is not None:
                    samples[name].append((a, b))
                    latencies[name] = {"reference": a, "candidate": b, "candidate_minus_reference": b - a}
            pair["latency_ns"] = latencies
        counts[status] += 1
        requests.append({**pair, "status": status})
    return {"schema": REPORT_SCHEMA, "workload_sha256": workload_sha, "model_sha256": workload["expected_model_sha256"],
            "tokenizer_sha256": expected_tokenizer_sha256, "reference": left_info, "candidate": right_info,
            "coverage": counts, "requests": requests, "latency_ns": {
                name: {"reference": _distribution(a for a, _ in values),
                       "candidate": _distribution(b for _, b in values),
                       "candidate_minus_reference": _distribution(b - a for a, b in values)}
                for name, values in samples.items()
            }}


def _read(path, limit):
    with path.open("rb") as handle:
        payload = handle.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("input exceeds the bounded JSON file size")
    return transport._loads(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    capture = actions.add_parser("capture")
    capture.add_argument("workload", type=Path)
    capture.add_argument("worker", nargs=argparse.REMAINDER)
    compare = actions.add_parser("compare")
    compare.add_argument("workload", type=Path)
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--tokenizer-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        workload = _read(args.workload, 1024 * 1024)
        if args.action == "capture":
            worker = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
            result = capture_pinned_stream(workload, worker)
        else:
            result = compare_stream_captures(workload, _read(args.reference, _CAPTURE_LIMIT),
                                             _read(args.candidate, _CAPTURE_LIMIT),
                                             expected_tokenizer_sha256=args.tokenizer_sha256)
        output = transport._json(result)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        print(f"inference-benchmarks.matched: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
