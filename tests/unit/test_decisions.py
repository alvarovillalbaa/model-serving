from hashlib import sha256
import json
import unittest

from model_serving.decisions import DecisionRuntime, memory_projection


class Adapter:
    @staticmethod
    def load(raw):
        if raw != b"fixture":
            raise ValueError("unsupported")

        def run(request, timings):
            timings.update(initial_read=0, refinement=0)
            if request["request_id"] == "fail":
                raise RuntimeError(request["text"])
            return {"request_id": request["request_id"]}

        return run

    @staticmethod
    def validate_request(value):
        if type(value) is not dict:
            raise ValueError("invalid input")

    @staticmethod
    def validate_response(request, response):
        if request["request_id"] == "invalid":
            raise ValueError("invalid response")


class DecisionRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.runtime = DecisionRuntime()
        self.pin = sha256(b"fixture").hexdigest()
        self.runtime.load(b"fixture", expected_sha256=self.pin, adapter=Adapter)
        self.request = {"request_id": "id", "questions": [{}], "text": "sensitive"}

    def test_trace_and_privacy(self):
        receipt = self.runtime.request(self.request, warmup=True)
        self.assertTrue(receipt["trace"]["warmup"])
        self.assertEqual(receipt["trace"]["status"], "ok")
        self.assertEqual(receipt["trace"]["artifact_sha256"], self.pin)
        self.assertIsNone(receipt["trace"]["device_energy_j"])
        self.assertNotIn("sensitive", json.dumps(receipt))
        for request, error in ((None, "invalid_request"), (dict(self.request, request_id="fail"), "readout_failed"),
                               (dict(self.request, request_id="invalid"), "invalid_response")):
            failed = self.runtime.request(request)
            self.assertIsNone(failed["response"])
            self.assertEqual(failed["trace"]["error"], error)
            self.assertNotIn("sensitive", json.dumps(failed))

    def test_failed_reload_and_unload(self):
        for pin in (self.pin, sha256(b"other").hexdigest()):
            with self.assertRaises(ValueError):
                self.runtime.load(b"other", expected_sha256=pin, adapter=Adapter)
            self.assertEqual(self.runtime.request(self.request)["trace"]["status"], "ok")
        self.assertFalse(self.runtime.unload()["ready"])
        with self.assertRaises(RuntimeError):
            self.runtime.request(self.request)

    def test_memory_math(self):
        model = {"parameters": 32002418688, "layers": 62, "kv_heads": 12, "head_dim": 128}
        graph = {"schema": "model-architectures.family/v1", "model": model,
                 "parameters": model["parameters"], "tensors": {"flat": [model["parameters"]]}}
        result = memory_projection(graph, live_tokens=8 * 4096)
        self.assertEqual(result["bf16_kv_bytes"] / 2**30, 11.625)
        self.assertEqual(result["ideal_int4_weight_bytes"], 16001209344)
        self.assertFalse(result["observed"])
        with self.assertRaises(ValueError):
            memory_projection(dict(graph, tensors={}), live_tokens=8)


if __name__ == "__main__":
    unittest.main()
