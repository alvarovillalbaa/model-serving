"""Offline acceptance example for S01, S02 and S06. No runtime or transport."""
import json
import unittest
from math import ceil
from pathlib import Path


FIXTURE = Path(__file__).parent / "fixtures" / "scheduled-chat-v1.json"


def replay(example):
    """Check one fixed-target, no-retry fixture against its frozen schedule."""
    schedule = {item["id"]: item for item in example["schedule"]}
    observations = example["observations"]
    if (len(schedule) != len(example["schedule"])
            or len(schedule) != len(observations)
            or set(schedule) != {obs["id"] for obs in observations}):
        raise ValueError("one observation required for every scheduled ID")
    limits = example["limits"]
    if example["profile"] != "scheduled-chat-example/v1" or limits["retries"] != 0:
        raise ValueError("unsupported example profile")
    timeout = limits["timeout_ms"]
    measured = []
    successful = []
    arrivals = []
    ends = []
    events = []
    counts = {"valid": 0, "rejected_before_dispatch": 0, "timeout": 0}
    for obs in observations:
        if obs["generation"] != example["target"]["generation"]:
            raise ValueError("target generation changed")
        request = schedule[obs["id"]]
        start, dispatch, end = request["at_ms"], obs["dispatch_ms"], obs["end_ms"]
        status = obs["status"]
        if status not in counts or end < start:
            raise ValueError("invalid outcome")
        if status == "rejected_before_dispatch":
            if dispatch is not None:
                raise ValueError("rejection has a dispatch")
        elif dispatch is None or not start <= dispatch < end:
            raise ValueError("invalid dispatch time")
        elapsed = end - start
        if status == "valid" and elapsed > timeout:
            raise ValueError("late success")
        if status == "timeout" and elapsed < timeout:
            raise ValueError("early timeout")
        if request["warmup"]:
            continue
        arrivals.append(start)
        ends.append(end)
        if dispatch is not None:
            events.extend([(dispatch, 1), (end, -1)])
        counts[status] += 1
        if status == "valid":
            successful.append(elapsed)
            measured.append(elapsed)
        else:
            measured.append(max(elapsed, timeout))

    # Half-open dispatch intervals release capacity before admitting at equal times.
    peak = active = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    if peak > limits["max_in_flight"]:
        raise ValueError("in-flight limit exceeded")
    if not arrivals or max(ends) <= min(arrivals):
        raise ValueError("empty measurement window")
    window = max(ends) - min(arrivals)

    def p95(values):
        return sorted(values)[ceil(0.95 * len(values)) - 1] if values else None

    return {
        **counts,
        "scheduled": len(arrivals),
        "dispatched": len(events) // 2,
        "peak_in_flight": peak,
        "window_ms": window,
        "overall_p95_ms": p95(measured),
        "success_p95_ms": p95(successful),
        "successful_requests_per_second": round(1000 * len(successful) / window, 2),
    }


class ScheduledChatExample(unittest.TestCase):
    def setUp(self):
        self.example = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_worked_example(self):
        self.assertEqual(replay(self.example), self.example["expected"])

    def test_missing_and_duplicate_observations(self):
        rows = self.example["observations"]
        removed = rows.pop()
        with self.assertRaisesRegex(ValueError, "every scheduled ID"):
            replay(self.example)
        rows.append(dict(removed, id=rows[0]["id"]))
        with self.assertRaisesRegex(ValueError, "every scheduled ID"):
            replay(self.example)

    def test_generation_drift(self):
        self.example["observations"][-1]["generation"] += 1
        with self.assertRaisesRegex(ValueError, "generation"):
            replay(self.example)

    def test_client_clock_regression(self):
        self.example["observations"][-1]["dispatch_ms"] = 29
        with self.assertRaisesRegex(ValueError, "dispatch time"):
            replay(self.example)

    def test_concurrency_cap(self):
        self.example["limits"]["max_in_flight"] = 1
        with self.assertRaisesRegex(ValueError, "in-flight"):
            replay(self.example)

    def test_zero_successes(self):
        for row in self.example["observations"]:
            if row["status"] == "valid":
                row.update(status="rejected_before_dispatch", dispatch_ms=None)
        result = replay(self.example)
        self.assertIsNone(result["success_p95_ms"])
        self.assertEqual(result["successful_requests_per_second"], 0)
        self.assertEqual(result["overall_p95_ms"], 100)
