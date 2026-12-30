"""Validate one closed observation window and summarize its request ledger."""

LEDGER_SCHEMA = "inference-benchmarks.observation-ledger/v1"
REPORT_SCHEMA = "inference-benchmarks.observation-summary/v1"
_IDENTITY_FIELDS = ("target_id", "workload_id", "token_count_rule")
_REQUEST_FIELDS = {
    "request_id", "phase", "offered_ns", "started_ns", "finished_ns",
    "outcome", "output_tokens", "first_token_ns",
}
_OUTCOMES = ("success", "error", "timeout", "not_dispatched")
_NS_PER_SECOND = 1_000_000_000


def _require_fields(record, fields, label):
    if not isinstance(record, dict) or record.keys() != fields:
        expected = ", ".join(sorted(fields))
        raise ValueError(f"{label} must be an object with fields {expected}")


def _require_identifier(value, label):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string without surrounding whitespace")


def _require_count(value, label):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{label} must be a nonnegative signed 64-bit integer")


def _validate_request(row, label, window_start, window_end):
    _require_fields(row, _REQUEST_FIELDS, label)
    _require_identifier(row["request_id"], f"{label}.request_id")
    phase = row["phase"]
    if phase not in ("warmup", "measurement"):
        raise ValueError(f"{label}.phase must be warmup or measurement")
    outcome = row["outcome"]
    if outcome not in _OUTCOMES:
        raise ValueError(f"{label}.outcome is unsupported")
    offered = row["offered_ns"]
    _require_count(offered, f"{label}.offered_ns")
    started, finished = row["started_ns"], row["finished_ns"]
    first, tokens = row["first_token_ns"], row["output_tokens"]
    if outcome == "not_dispatched":
        if any(value is not None for value in (started, finished, first, tokens)):
            raise ValueError(f"{label}.not_dispatched requires null dispatch and output fields")
    else:
        _require_count(started, f"{label}.started_ns")
        _require_count(finished, f"{label}.finished_ns")
        if offered > started:
            raise ValueError(f"{label}.offered_ns must be at or before started_ns")
        if finished <= started:
            raise ValueError(f"{label}.finished_ns must be after started_ns")
        if outcome == "success" or tokens is not None:
            _require_count(tokens, f"{label}.output_tokens")
        if first is not None:
            _require_count(first, f"{label}.first_token_ns")
            if not started <= first <= finished or not tokens:
                raise ValueError(f"{label}.first_token_ns requires a valid interval and positive token count")
    if phase == "warmup":
        if offered >= window_start or (finished is not None and finished > window_start):
            raise ValueError(f"{label} warmup must end by the measurement window start")
    else:
        if not window_start <= offered < window_end:
            raise ValueError(f"{label}.offered_ns must be within the measurement window")
        if finished is not None and finished > window_end:
            raise ValueError(f"{label} must finish by the measurement window end")


def _distribution(samples):
    ordered = sorted(samples)
    size = len(ordered)
    if not size:
        return {"samples": 0, "p50": None, "p95": None}
    return {
        "samples": size,
        "p50": ordered[(50 * size + 99) // 100 - 1],
        "p95": ordered[(95 * size + 99) // 100 - 1],
    }


def _peak_in_flight(started):
    events = [(row["started_ns"], 1) for row in started]
    events.extend((row["finished_ns"], -1) for row in started)
    active = 0
    peak = 0
    # End events sort first when requests hand off at the same timestamp.
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return peak


def summarize_ledger(ledger: dict) -> dict:
    """Return a v1 summary for a validated ledger without mutating it.

    The producer provides all timestamps and token counts. Invalid records
    raise ValueError before a report is returned.
    """
    _require_fields(ledger, {"schema", "window", "requests", *_IDENTITY_FIELDS}, "ledger")
    if ledger["schema"] != LEDGER_SCHEMA:
        raise ValueError(f"ledger.schema must be {LEDGER_SCHEMA}")
    for field in _IDENTITY_FIELDS:
        _require_identifier(ledger[field], field)
    window = ledger["window"]
    _require_fields(window, {"start_ns", "end_ns"}, "window")
    start, end = window["start_ns"], window["end_ns"]
    _require_count(start, "window.start_ns")
    _require_count(end, "window.end_ns")
    if end <= start:
        raise ValueError("window.end_ns must be after window.start_ns")
    if not isinstance(ledger["requests"], list):
        raise ValueError("requests must be an array")

    by_outcome = {outcome: [] for outcome in _OUTCOMES}
    seen_ids = set()
    warmup = 0
    for index, row in enumerate(ledger["requests"]):
        _validate_request(row, f"requests[{index}]", start, end)
        if row["request_id"] in seen_ids:
            raise ValueError(f"requests[{index}] has a duplicate request_id")
        seen_ids.add(row["request_id"])
        if row["phase"] == "warmup":
            warmup += 1
        else:
            by_outcome[row["outcome"]].append(row)

    successes = by_outcome["success"]
    failed = by_outcome["error"] + by_outcome["timeout"]
    started = successes + failed
    offered = len(started) + len(by_outcome["not_dispatched"])
    total_success = len(successes)
    success_tokens = sum(row["output_tokens"] for row in successes)
    partial_counts = [row["output_tokens"] for row in failed if row["output_tokens"] is not None]
    seconds = (end - start) / _NS_PER_SECOND

    return {
        "schema": REPORT_SCHEMA,
        **{field: ledger[field] for field in _IDENTITY_FIELDS},
        "window": dict(window),
        "counts": {
            "warmup": warmup,
            "offered": offered,
            "started": len(started),
            **{outcome: len(rows) for outcome, rows in by_outcome.items()},
            "unknown_token_counts": len(failed) - len(partial_counts),
        },
        "rates": {
            "offered_requests_per_second": offered / seconds,
            "successes_per_second": total_success / seconds,
            "successful_tokens_per_second": success_tokens / seconds,
            "success_per_started": total_success / len(started) if started else None,
            "success_per_offered": total_success / offered if offered else None,
        },
        "tokens": {"successful": success_tokens, "observed_partial": sum(partial_counts)},
        "peak_in_flight": _peak_in_flight(started),
        "completion_latency_ns": _distribution(
            row["finished_ns"] - row["started_ns"] for row in successes
        ),
        "time_to_first_token_ns": _distribution(
            row["first_token_ns"] - row["started_ns"]
            for row in successes if row["first_token_ns"] is not None
        ),
    }
