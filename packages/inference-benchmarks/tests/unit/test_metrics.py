"""T1 tests with hand-calculated request timelines."""

import copy
import itertools
import unittest

from inference_benchmarks import summarize_ledger

SECOND = 1_000_000_000


def request(request_id, start, end, outcome="success", tokens=10, first=None):
    return {
        "request_id": request_id,
        "phase": "measurement",
        "offered_ns": start,
        "started_ns": start,
        "finished_ns": end,
        "outcome": outcome,
        "output_tokens": tokens,
        "first_token_ns": first,
    }


def ledger(*requests):
    return {
        "schema": "inference-benchmarks.observation-ledger/v1",
        "target_id": "synthetic-target",
        "workload_id": "synthetic-workload",
        "token_count_rule": "authored-counts",
        "window": {"start_ns": SECOND, "end_ns": 3 * SECOND},
        "requests": list(requests),
    }


class MetricsTests(unittest.TestCase):
    def test_overlapping_requests_use_one_window_and_all_failure_denominators(self):
        samples = ledger(
            request("s", SECOND, 2 * SECOND, tokens=100, first=SECOND + 2),
            request("t", SECOND + 1, 3 * SECOND, "timeout", 20, SECOND + 4),
            request("e", 2 * SECOND, 3 * SECOND, "error", None),
            {**request("d", None, None, "not_dispatched", None), "offered_ns": 2 * SECOND},
        )
        report = summarize_ledger(samples)
        self.assertEqual(report["counts"], {
            "warmup": 0, "offered": 4, "started": 3, "success": 1, "timeout": 1,
            "error": 1, "not_dispatched": 1, "unknown_token_counts": 1,
        })
        self.assertEqual(report["rates"], {
            "offered_requests_per_second": 2.0, "successes_per_second": 0.5,
            "successful_tokens_per_second": 50.0, "success_per_started": 1 / 3,
            "success_per_offered": 0.25,
        })
        self.assertEqual(report["tokens"], {"successful": 100, "observed_partial": 20})
        self.assertEqual(report["peak_in_flight"], 2)
        self.assertEqual(report["completion_latency_ns"], {
            "samples": 1, "p50": SECOND, "p95": SECOND,
        })
        self.assertEqual(report["time_to_first_token_ns"], {"samples": 1, "p50": 2, "p95": 2})

    def test_warmup_and_queue_delay_stay_out_of_measured_latency(self):
        warmup = {**request("warm", 0, SECOND, tokens=500), "phase": "warmup"}
        measured = {**request("one", SECOND + 5, SECOND + 10), "offered_ns": SECOND}
        report = summarize_ledger(ledger(measured, warmup))
        self.assertEqual(report["counts"]["warmup"], 1)
        self.assertEqual(report["counts"]["offered"], 1)
        self.assertEqual(report["tokens"]["successful"], 10)
        self.assertEqual(report["completion_latency_ns"]["p50"], 5)

    def test_nearest_rank_distributions_handle_missing_first_token_events(self):
        samples = [
            request("four", SECOND, SECOND + 400, first=SECOND + 30),
            request("one", SECOND, SECOND + 100, first=SECOND + 10),
            request("three", SECOND, SECOND + 300),
            request("two", SECOND, SECOND + 200, tokens=0),
        ]
        report = summarize_ledger(ledger(*samples))
        self.assertEqual(report["completion_latency_ns"], {"samples": 4, "p50": 200, "p95": 400})
        self.assertEqual(report["time_to_first_token_ns"], {"samples": 2, "p50": 10, "p95": 30})

    def test_nearest_rank_p95_is_not_always_the_maximum(self):
        report = summarize_ledger(ledger(*(
            request(str(duration), SECOND, SECOND + duration) for duration in reversed(range(1, 21))
        )))
        self.assertEqual(report["completion_latency_ns"], {"samples": 20, "p50": 10, "p95": 19})

    def test_empty_and_all_dropped_windows_keep_undefined_ratios_distinct(self):
        dropped = {**request("d", None, None, "not_dispatched", None), "offered_ns": SECOND}
        for samples, expected_completion in ((ledger(), None), (ledger(dropped), 0.0)):
            with self.subTest(samples=samples):
                report = summarize_ledger(samples)
                self.assertEqual(report["time_to_first_token_ns"], {
                    "samples": 0, "p50": None, "p95": None,
                })
                self.assertIsNone(report["completion_latency_ns"]["p95"])
                self.assertIsNone(report["rates"]["success_per_started"])
                self.assertEqual(report["rates"]["success_per_offered"], expected_completion)
                self.assertEqual(report["rates"]["successful_tokens_per_second"], 0.0)
                self.assertEqual(report["peak_in_flight"], 0)

    def test_all_errors_retain_defined_zero_success_per_started(self):
        report = summarize_ledger(ledger(request("e", SECOND, SECOND + 1, "error", 0)))
        self.assertEqual(report["rates"]["success_per_started"], 0.0)
        self.assertIsNone(report["completion_latency_ns"]["p50"])
        self.assertEqual(report["counts"]["unknown_token_counts"], 0)

    def test_concurrency_uses_half_open_intervals_for_every_input_permutation(self):
        samples = [
            request("one", SECOND, SECOND + 5),
            request("two", SECOND + 5, SECOND + 10),
            request("three", SECOND + 5, SECOND + 12),
        ]
        reference = summarize_ledger(ledger(*samples))
        self.assertEqual(reference["peak_in_flight"], 2)
        for ordering in itertools.permutations(samples):
            self.assertEqual(summarize_ledger(ledger(*ordering)), reference)

    def test_validation_accepts_large_monotonic_origin_without_losing_nanoseconds(self):
        base = 2**53
        samples = ledger(request("one", base + 1, base + 3, first=base + 2))
        samples["window"] = {"start_ns": base, "end_ns": base + 10}
        report = summarize_ledger(samples)
        self.assertEqual(report["completion_latency_ns"]["p50"], 2)
        self.assertEqual(report["time_to_first_token_ns"]["p50"], 1)

    def test_public_api_does_not_mutate_ledger(self):
        samples = ledger(request("one", SECOND, SECOND + 5))
        original = copy.deepcopy(samples)
        report = summarize_ledger(samples)
        report["window"]["start_ns"] = 0
        self.assertEqual(samples, original)

    def test_rejects_malformed_top_level_records(self):
        for patch, message in (
            ({"schema": "future-version"}, "schema"),
            ({"target_id": " "}, "target_id"),
            ({"workload_id": 1}, "workload_id"),
            ({"token_count_rule": ""}, "token_count_rule"),
            ({"window": {"start_ns": 1, "end_ns": 1}}, "window"),
            ({"window": {"start_ns": False, "end_ns": 1}}, "start_ns"),
            ({"window": {"start_ns": 0, "end_ns": 2**63}}, "end_ns"),
            ({"requests": {}}, "requests"),
            ({"extra": 1}, "ledger"),
        ):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, message):
                summarize_ledger({**ledger(), **patch})

    def test_rejects_invalid_request_semantics(self):
        good = request("ok", SECOND + 2, 2 * SECOND, first=SECOND + 3)
        cases = (
            ({"outcome": []}, "outcome"),
            ({"phase": "other"}, "phase"),
            ({"offered_ns": SECOND + 3}, "offered_ns"),
            ({"offered_ns": SECOND - 1}, "measurement"),
            ({"offered_ns": 3 * SECOND}, "offered_ns"),
            ({"finished_ns": None}, "finished_ns"),
            ({"finished_ns": SECOND + 2}, "finished_ns"),
            ({"finished_ns": 3 * SECOND + 1}, "measurement"),
            ({"started_ns": -1}, "started_ns"),
            ({"first_token_ns": SECOND}, "first_token_ns"),
            ({"first_token_ns": 2 * SECOND + 1}, "first_token_ns"),
            ({"output_tokens": False}, "output_tokens"),
            ({"output_tokens": -1}, "output_tokens"),
            ({"output_tokens": None}, "output_tokens"),
            ({"output_tokens": 0}, "first_token_ns"),
            ({"outcome": "not_dispatched"}, "not_dispatched"),
            ({"phase": "warmup", "offered_ns": 0}, "warmup"),
            ({"invented": 1}, "requests"),
        )
        for patch, message in cases:
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, message):
                summarize_ledger(ledger({**good, **patch}))

    def test_rejects_duplicate_identity_even_across_phases(self):
        warmup = {**request("id", 0, SECOND), "phase": "warmup"}
        with self.assertRaisesRegex(ValueError, "duplicate request_id"):
            summarize_ledger(ledger(warmup, request("id", SECOND, 2 * SECOND)))
