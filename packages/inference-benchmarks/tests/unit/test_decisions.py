"""Analytic ledgers only. No timing claims or inference."""
import copy
import unittest

from inference_benchmarks.decisions import compare, fingerprint


def records():
    workload = {"schema": "decision-workload/v1", "conditions_sha256": "c" * 64,
                "scorer_sha256": "d" * 64, "currency": "USD", "requests": [], "timeout_ns": 200}
    observations = []
    for seed in range(3):
        for block in ("one", "two", "three"):
            for state in ("a", "b"):
                rid = f"q{len(observations)}"
                offered = len(observations) * 500
                workload["requests"].append(dict(request_id=rid, input_sha256=fingerprint(rid),
                    family="arithmetic", state=state, block=block, seed=seed, decisions=4,
                    scheduled_ns=offered))
                observations.append(dict(request_id=rid, input_sha256=fingerprint(rid), outcome="ok",
                    variable_cost=0.1, validated_ns=offered+100, score={
                        "scorer_sha256": "d" * 64, "correct": 3, "covered": 4, "critical": False,
                        "workflow": True, "brier": .2}))
    left = {"workload_sha256": fingerprint(workload), "artifact_sha256": "a" * 64,
            "fixed_cost": 1000, "observations": observations}
    right = copy.deepcopy(left)
    right["artifact_sha256"] = "b" * 64
    for row in right["observations"]:
        row["validated_ns"] -= 25
        row["score"]["correct"] = 4
    return workload, left, right


class DecisionChecks(unittest.TestCase):
    def test_inclusive_two_point_gain(self):
        workload, a, b = records()
        for request in workload["requests"]:
            request["decisions"] = 100
        a["workload_sha256"] = b["workload_sha256"] = fingerprint(workload)
        for left, right in zip(a["observations"], b["observations"]):
            left["score"].update(correct=28, covered=100)
            right["score"].update(correct=30, covered=100, brier=.205)
            right["variable_cost"] = .05
        self.assertEqual(compare(workload, a, b, draws=1000)["concerns"], [])
        for right in b["observations"]:
            right["score"]["correct"] = 29
        self.assertIn("joint_margin", compare(workload, a, b, draws=1000)["concerns"])

    def test_paired_bounds_and_amortization(self):
        plan, left, right = records()
        right["observations"].reverse()
        result = compare(plan, left, right, draws=1000)
        self.assertEqual(result["scope"], "exploratory")
        self.assertEqual(result["concerns"], [])
        self.assertAlmostEqual(result["candidate"]["cost_per_correct"]["1000000"], .101 / 4)
        self.assertEqual(result["paired_bounds"]["accuracy_gain"], .25)
        self.assertAlmostEqual(result["paired_bounds"]["p95_ratio"], .75)
        self.assertAlmostEqual(result["paired_bounds"]["cost_ratio"], .75)

    def test_missing_is_failed_timed_out_and_unpriced(self):
        plan, a, b = records()
        b["observations"].pop()
        result = compare(plan, a, b)
        self.assertEqual(result["candidate"]["p95_ns"], 200)
        self.assertEqual(result["candidate"]["correct"], 68)
        self.assertEqual(result["candidate"]["decisions"], 72)
        self.assertEqual(result["candidate"]["failures"], 1)
        self.assertIsNone(result["effects"]["cost_ratio"])
        self.assertIn("brier_missing_or_worse", result["concerns"])

    def test_failure_retains_queueing_and_cost(self):
        plan, a, b = records()
        b["observations"][0].update(validated_ns=315, score=None, outcome="timeout")
        result = compare(plan, a, b)["candidate"]
        self.assertEqual(result["p95_ns"], 315)
        self.assertAlmostEqual(result["cost_per_correct"]["1000000"], 18*.101/68)
        self.assertEqual(result["valid_latency_ns"]["95"], 75)

    def test_macro_mean_and_new_critical(self):
        plan, a, b = records()
        plan["requests"][0]["family"] = "contrast"
        plan["requests"][0]["state"] = "contrast-1"
        a["workload_sha256"] = b["workload_sha256"] = fingerprint(plan)
        b["observations"][0]["score"].update(critical=True, correct=0)
        result = compare(plan, a, b)
        self.assertEqual(result["candidate"]["accuracy"], .5)
        self.assertIn("new_critical_failure", result["concerns"])
        self.assertIn("family_regression", result["concerns"])
        self.assertIsNone(compare(plan, a, b, draws=1000)["paired_bounds"])

    def test_zero_correct_and_unknown_cost(self):
        plan, a, b = records()
        for row in b["observations"]:
            row["score"].update(correct=0)
        a["fixed_cost"] = None
        result = compare(plan, a, b)
        self.assertIsNone(result["candidate"]["cost_per_correct"]["10000"])
        self.assertIsNone(result["baseline"]["cost_per_correct"]["10000"])

    def test_reject_incomparable_or_invalid_scores(self):
        for change in ({"request_id": "q1"}, {"input_sha256": "0"*64},
                       {"validated_ns": 201}, {"variable_cost": -1}):
            plan, a, b = records()
            b["observations"][0].update(change)
            with self.assertRaises(ValueError):
                compare(plan, a, b)
        for change in ({"scorer_sha256": "5"*64}, {"covered": 3},
                       {"correct": True}, {"brier": float("nan")}):
            plan, a, b = records()
            b["observations"][0]["score"].update(change)
            with self.assertRaises(ValueError):
                compare(plan, a, b)
        plan, a, b = records()
        plan["timeout_ns"] = 100
        with self.assertRaises(ValueError):
            compare(plan, a, b)
