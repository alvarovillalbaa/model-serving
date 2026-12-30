"""T2 bounded pipe capture against a scripted local JSONL peer."""

import sys
import unittest

from inference_benchmarks.capture import capture

FIXTURE = r"""
from hashlib import sha256
import json, sys, time, uuid
server_id = uuid.uuid4().hex
profile = sys.argv[1] if len(sys.argv) > 1 else None
ready = {"schema":"model-serving.jsonl-ready/v1", "status":"ready",
         "model_sha256":"a"*64, "server_id":server_id, "target_id":"b"*64}
if profile:
    identity = {"profile":profile, "model_sha256":"a"*64, "tokenizer_sha256":"b"*64,
                "backend_sha256":"c"*64, "context_tokens":32, "max_output_tokens":8, "max_requests":32}
    if profile == "portable-cpu-jsonl-stream/v2":
        identity.update(eos_token_id=259, stream_protocol="model-serving.jsonl-stream/v2")
    elif profile == "portable-cpu-jsonl-batch/v1":
        identity.update(max_batch_items=4)
    target = json.dumps(identity, sort_keys=True, separators=(",", ":")) + "\n"
    ready.update(**identity, target_id=sha256(target.encode()).hexdigest())
print(json.dumps(ready), flush=True)
for line in sys.stdin:
    message = json.loads(line)
    reply = {"schema":"model-serving.jsonl-response/v1", "id":message["id"],
             "server_id":server_id, "outcome":"success"}
    operation = message["operation"]
    request = message.get("request", {})
    case = request.get("case")
    if case == "timeout":
        time.sleep(5)
    if case == "error":
        reply.update(outcome="error", error={"code":"fixture_error"})
    elif case == "malformed":
        reply["id"] = "wrong"
    else:
        reply["data"] = {"usage":{"completion_tokens":3}} if operation == "chat" else {"status":"stopped"}
        if operation == "chat" and profile:
            reply["data"].update(object="chat.completion", model="a"*64)
            if case == "wrong_model":
                reply["data"]["model"] = "f"*64
            elif case == "no_model":
                del reply["data"]["model"]
            elif case == "wrong_object":
                reply["data"]["object"] = "status"
        if operation == "chat" and "token_ids" in request:
            reply["data"]["token_ids"] = request["token_ids"]
    print(json.dumps(reply), flush=True)
    if operation == "stop":
        break
"""


def row(name, case="ok", offset=0):
    return {"request_id": name, "request": {"case": case}, "offset_ns": offset}


def workload(*rows, workers=2, timeout=1000, warmup=None):
    return {"schema": "inference-benchmarks.jsonl-workload/v1", "workload_id": "fixture/v1",
            "expected_model_sha256": "a" * 64, "workers": workers, "timeout_ms": timeout,
            "startup_timeout_ms": 15_000,
            "warmup": warmup, "requests": list(rows)}


class CaptureTests(unittest.TestCase):
    def capture(self, value, *worker_args):
        return capture(value, [sys.executable, "-I", "-B", "-c", FIXTURE, *worker_args])

    def test_simultaneous_arrivals_drop_at_capacity_and_preserve_errors(self):
        result = self.capture(workload(row("one"), row("two", "error"), row("dropped"), warmup={"case": "ok"}))
        counts = result["summary"]["counts"]
        self.assertEqual(counts, {"warmup": 2, "offered": 3, "started": 2, "success": 1,
                                  "error": 1, "timeout": 0, "not_dispatched": 1, "unknown_token_counts": 1})
        self.assertEqual(result["summary"]["tokens"]["successful"], 3)
        self.assertEqual(result["summary"]["time_to_first_token_ns"]["samples"], 0)
        self.assertNotIn("dropped", result["observations"])
        self.assertEqual(result["observations"]["two"]["response"]["error"]["code"], "fixture_error")
        self.assertEqual([item["exit_code"] for item in result["teardown"]], [0, 0])
        self.assertTrue(all(not row["forced"] for row in result["teardown"]))

    def test_timeout_terminates_worker_and_later_work_remains_dropped(self):
        result = self.capture(workload(row("late", "timeout"), row("next", offset=700_000_000),
                                       workers=1, timeout=350))
        rows = result["ledger"]["requests"]
        self.assertEqual([item["outcome"] for item in rows], ["timeout", "not_dispatched"])
        self.assertTrue(result["teardown"][0]["forced"])
        self.assertIsNotNone(result["teardown"][0]["exit_code"])

    def test_wrong_response_identity_retires_worker(self):
        result = self.capture(workload(row("broken", "malformed"), workers=1))
        self.assertEqual(result["ledger"]["requests"][0]["outcome"], "error")
        self.assertIn("identity", result["observations"]["broken"]["transport_error"])
        self.assertTrue(result["teardown"][0]["forced"])

    def test_buffered_success_requires_the_portable_completion_model_and_object(self):
        for profile in ("portable-cpu-jsonl/v1", "portable-cpu-jsonl-stream/v2", "portable-cpu-jsonl-batch/v1"):
            with self.subTest(profile=profile):
                result = self.capture(workload(row("valid"), workers=1), profile)
                self.assertEqual(result["ledger"]["requests"][0]["outcome"], "success")
                self.assertEqual(result["summary"]["tokens"]["successful"], 3)
                result = self.capture(workload(row("reply", "wrong_model"),
                                               row("later", offset=120_000_000), workers=1), profile)
                self.assertEqual([item["outcome"] for item in result["ledger"]["requests"]],
                                 ["error", "not_dispatched"])
                self.assertIsNone(result["ledger"]["requests"][0]["output_tokens"])
                observation = result["observations"]["reply"]
                self.assertEqual(observation["response"]["data"]["model"], "f" * 64)
                self.assertIn("completion identity", observation["transport_error"])
                self.assertTrue(result["teardown"][0]["forced"])

        for case in ("no_model", "wrong_object", "request_model"):
            with self.subTest(case=case):
                request = row("reply", case)
                if case == "request_model":
                    request["request"]["model"] = "f" * 64
                result = self.capture(workload(request, workers=1), "portable-cpu-jsonl/v1")
                self.assertEqual(result["summary"]["tokens"]["successful"], 0)
                self.assertIn("completion identity", result["observations"]["reply"]["transport_error"])

    def test_explicit_completion_ids_agree_with_usage_and_use_exact_integers(self):
        request = row("reply")
        request["request"]["token_ids"] = [0, 169, 259]
        result = self.capture(workload(request, workers=1))
        self.assertEqual(result["summary"]["tokens"]["successful"], 3)
        self.assertEqual(result["ledger"]["requests"][0]["output_tokens"], 3)
        self.assertFalse(result["teardown"][0]["forced"])

        for token_ids in ([0, 169], [0, 169, 259, 1], None, [False, 169, 259],
                          [0, 169.0, 259], [-1, 169, 259], [0, 169, 2**63]):
            with self.subTest(token_ids=token_ids):
                request["request"]["token_ids"] = token_ids
                result = self.capture(workload(request, workers=1))
                row_result, = result["ledger"]["requests"]
                self.assertEqual((row_result["outcome"], row_result["output_tokens"]), ("error", None))
                self.assertEqual(result["summary"]["tokens"], {"successful": 0, "observed_partial": 0})
                self.assertEqual(result["summary"]["counts"]["unknown_token_counts"], 1)
                self.assertEqual(result["summary"]["completion_latency_ns"]["samples"], 0)
                observation = result["observations"]["reply"]
                self.assertEqual(observation["response"]["data"]["token_ids"], token_ids)
                self.assertIn("completion token", observation["transport_error"])
                self.assertTrue(result["teardown"][0]["forced"])

    def test_workload_validates_before_spawning_and_checks_ready_model(self):
        cases = (
            (workload(row("same"), row("same")), "repeated"),
            (workload(row("a", offset=-1)), "offset"),
            (workload(row("a"), workers=True), "workers"),
            ({**workload(row("a")), "expected_model_sha256": "bad"}, "identities"),
        )
        for candidate, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                capture(candidate, ["/nonexistent/worker"])
        with self.assertRaisesRegex(ValueError, "differs from the workload pin"):
            self.capture({**workload(row("a")), "expected_model_sha256": "0" * 64})
