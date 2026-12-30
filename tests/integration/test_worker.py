"""T2 real local protocol over subprocess pipes and known-answer model weights."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from model_architectures import make_parameters, parameter_sections, serialize_model
from model_tokenizers import train


def chat(id, **overrides):
    return {"id": id, "operation": "chat",
            "request": {"messages": [{"role": "user", "content": "é?"}], "max_tokens": 2, **overrides}}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tokenizer = train(["fixture"], max_merges=0)
        info = tokenizer.inspect()
        self.reference = {"revision": info["revision"], "sha256": info["artifact_sha256"]}
        self.tokenizer = self.root / "tokenizer.json"
        self.tokenizer.write_bytes(tokenizer.artifact_bytes())
        self.model = self.root / "model.json"
        self.roots = [Path(importlib.util.find_spec(name).origin).resolve().parents[1] for name in
                      ("model_serving", "model_architectures", "model_data", "model_tokenizers")]

    def model_digest(self, winner):
        parameters = make_parameters(263, 24, dimension=2)
        zero = [0.0] * len(parameters.values)
        bias = parameter_sections(parameters)[-1]
        zero[bias.start + winner] = 1.0
        raw = serialize_model(replace(parameters, values=tuple(zero)), self.reference)
        self.model.write_bytes(raw)
        return sha256(raw).hexdigest()

    def run_worker(self, commands=(), *, winner=65, cap=32, bad_hash=False, raw=None,
                   module="model_serving", backend="cpu-reference", artifact_paths=None, timeout=10):
        digest = self.model_digest(winner)
        paths = {"model": self.model, "tokenizer": self.tokenizer, **(artifact_paths or {})}
        if raw is None:
            raw = b"".join(json.dumps(frame).encode() + b"\n" for frame in commands)
        return subprocess.run([sys.executable, "-B", "-S", "-m", module, "--backend", backend,
            "--model", str(paths["model"]), "--model-sha256", "0" * 64 if bad_hash else digest,
            "--tokenizer", str(paths["tokenizer"]), "--tokenizer-sha256", self.reference["sha256"],
            "--max-requests", str(cap)], cwd=self.root,
            env={"PYTHONPATH": os.pathsep.join(map(str, self.roots))}, input=raw, capture_output=True, timeout=timeout)

    def test_one_loaded_worker_can_serve_status_chat_limits_and_stop(self):
        run = self.run_worker([{"id": "before", "operation": "status"}, chat("greedy"), chat("over"),
                               {"id": "after", "operation": "status"}, {"id": "bye", "operation": "stop"}], cap=1)
        self.assertEqual(run.returncode, 0, run.stderr)
        ready, before, answer, over, after, stop = map(json.loads, run.stdout.splitlines())
        self.assertEqual({row["server_id"] for row in (before, answer, over, after, stop)}, {ready["server_id"]})
        self.assertEqual(ready["model_sha256"], sha256(self.model.read_bytes()).hexdigest())
        self.assertEqual(ready["tokenizer_sha256"], self.reference["sha256"])
        self.assertEqual(before["data"]["attempted"], 0)
        data = answer["data"]
        self.assertEqual(data["choices"][0]["message"]["content"], "AA")
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(data["usage"], {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9})
        self.assertEqual(data["token_ids"], [65, 65])
        self.assertGreater(data["timing"]["execution_ns"], 0)
        self.assertIsNone(data["timing"]["first_token_ns"])
        self.assertEqual(over["error"]["code"], "unavailable")
        self.assertEqual(after["data"]["attempted"], 1)
        self.assertEqual(stop["data"]["status"], "stopped")

    def test_eos_is_counted_without_appearing_as_text(self):
        run = self.run_worker([chat("end")], winner=259)
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads(run.stdout.splitlines()[1])["data"]
        self.assertEqual(data["token_ids"], [259])
        self.assertEqual(data["usage"]["completion_tokens"], 1)
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["choices"][0]["message"]["content"], "")

    def test_request_rejections_are_typed_and_worker_can_continue(self):
        bad_cases = [chat("stream", stream=True), chat("temp", temperature=True), chat("cap", max_tokens=9),
                     chat("model", model="unknown"),
                     chat("ctx", messages=[{"role": "user", "content": "z" * 23}]),
                     chat("role", messages=[{"role": "assistant", "content": "x"}])]
        run = self.run_worker([*bad_cases, chat("ok")])
        self.assertEqual(run.returncode, 0, run.stderr)
        frames = list(map(json.loads, run.stdout.splitlines()))
        self.assertEqual([response["error"]["code"] for response in frames[1:-1]], ["invalid_request"] * 6)
        self.assertEqual(frames[-1]["outcome"], "success")

    def test_wrong_pin_and_envelope_fail_at_the_documented_boundaries(self):
        bad = self.run_worker(bad_hash=True)
        self.assertEqual(bad.returncode, 1)
        self.assertEqual(bad.stdout, b"")
        for raw in (b" " * 8192 + b"\n", b'{"id":"x","id":"y","operation":"status"}\n'):
            with self.subTest(sample=raw[:10]):
                run = self.run_worker(raw=raw)
                self.assertEqual(run.returncode, 1)
                self.assertEqual(len(run.stdout.splitlines()), 1)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX named pipes")
    def test_launchers_reject_fifo_artifacts_before_readiness(self):
        fifo = self.root / "unconnected-pipe"
        os.mkfifo(fifo)
        for module in ("model_serving", "model_serving.streaming", "model_serving.batching"):
            for role in ("model", "tokenizer"):
                with self.subTest(module=module, role=role):
                    run = self.run_worker(module=module, backend="cpu-kv", artifact_paths={role: fifo}, timeout=2)
                    self.assertEqual(run.returncode, 1, run.stderr)
                    self.assertEqual(run.stdout, b"")
                    self.assertIn(b"artifact must be a regular file", run.stderr)

    @unittest.skipUnless(os.name == "posix", "requires symlink support")
    def test_launch_accepts_symlinks_to_pinned_regular_artifacts(self):
        model_link, tokenizer_link = self.root / "model-link", self.root / "tokenizer-link"
        model_link.symlink_to(self.model.name)
        tokenizer_link.symlink_to(self.tokenizer.name)
        run = self.run_worker([chat("greedy")], artifact_paths={"model": model_link, "tokenizer": tokenizer_link})
        self.assertEqual(run.returncode, 0, run.stderr)
        ready, answer = map(json.loads, run.stdout.splitlines())
        self.assertEqual(ready["model_sha256"], sha256(self.model.read_bytes()).hexdigest())
        self.assertEqual(ready["tokenizer_sha256"], self.reference["sha256"])
        self.assertEqual(answer["data"]["token_ids"], [65, 65])

    def test_each_artifact_byte_limit_applies_before_readiness(self):
        oversized = self.root / "oversized"
        for role, limit in (("model", 1024 * 1024), ("tokenizer", 16_384)):
            with self.subTest(role=role):
                oversized.write_bytes(b" " * (limit + 1))
                run = self.run_worker(artifact_paths={role: oversized})
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertEqual(run.stdout, b"")
                self.assertIn(b"artifact exceeds its local size limit", run.stderr)

    def test_reserved_non_eos_output_is_reported_as_error(self):
        run = self.run_worker([chat("bad")], winner=258)
        self.assertEqual(run.returncode, 0, run.stderr)
        frame = json.loads(run.stdout.splitlines()[1])
        self.assertEqual(frame["error"]["code"], "model_output_error")

    def test_batch_preserves_order_ragged_usage_and_the_single_chat_contract(self):
        singles = [chat("short", max_tokens=1), chat("long", max_tokens=3, messages=[
            {"role": "user", "content": "é? x"}])]
        batch = {"id": "pair", "operation": "chat_batch", "request": [row["request"] for row in singles]}
        run = self.run_worker([*singles, batch, {"id": "stop", "operation": "stop"}],
                              module="model_serving.batching", backend="cpu-kv")
        self.assertEqual(run.returncode, 0, run.stderr)
        ready, short, long, pair, stop = map(json.loads, run.stdout.splitlines())
        self.assertEqual((ready["profile"], ready["max_batch_items"]), ("portable-cpu-jsonl-batch/v1", 4))
        self.assertEqual(pair["schema"], "model-serving.jsonl-batch-response/v1")
        self.assertEqual(pair["outcome"], "success")
        self.assertEqual({frame["server_id"] for frame in (short, long, pair, stop)}, {ready["server_id"]})
        for item, response in zip(pair["data"]["items"], (short, long), strict=True):
            response["data"].pop("timing")
            self.assertEqual(item, response["data"])
        self.assertEqual([item["token_ids"] for item in pair["data"]["items"]], [[65], [65, 65, 65]])
        self.assertGreater(pair["data"]["timing"]["execution_ns"], 0)
        self.assertIsNone(pair["data"]["timing"]["first_token_ns"])
        self.assertEqual(stop["data"]["attempted"], 4)
        legacy = self.run_worker([batch], backend="cpu-kv")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        baseline, rejected = map(json.loads, legacy.stdout.splitlines())
        self.assertNotEqual(baseline["target_id"], ready["target_id"])
        self.assertEqual(rejected["error"]["code"], "unsupported_operation")

    def test_batch_failure_and_request_budget_are_atomic(self):
        good = chat("valid")["request"]

        def batch(id, items):
            return {"id": id, "operation": "chat_batch", "request": items}

        commands = [batch("too-many", [good] * 5), batch("malformed", [good, {**good, "stream": True}]),
                    batch("insufficient", [good, good]), {"id": "status", "operation": "status"},
                    batch("one", [good]), {"id": "stop", "operation": "stop"}]
        run = self.run_worker(commands, module="model_serving.batching", backend="cpu-kv", winner=259, cap=3)
        self.assertEqual(run.returncode, 0, run.stderr)
        _, too_many, malformed, insufficient, status, one, stop = map(json.loads, run.stdout.splitlines())
        for response, code in ((too_many, "invalid_request"), (malformed, "invalid_request"), (insufficient, "unavailable")):
            self.assertEqual(response["error"]["code"], code)
            self.assertNotIn("data", response)
        self.assertIn("batch item 1", malformed["error"]["message"])
        self.assertEqual(status["data"]["attempted"], 2)
        (eos,) = one["data"]["items"]
        self.assertEqual((eos["token_ids"], eos["choices"][0]["message"]["content"], eos["choices"][0]["finish_reason"]),
                         ([259], "", "stop"))
        self.assertEqual(stop["data"]["attempted"], 3)

        run = self.run_worker([batch("undecodable", [good, good]), {"id": "stop", "operation": "stop"}],
                              module="model_serving.batching", backend="cpu-kv", winner=258)
        self.assertEqual(run.returncode, 0, run.stderr)
        _, undecodable, stop = map(json.loads, run.stdout.splitlines())
        self.assertEqual(undecodable["error"]["code"], "model_output_error")
        self.assertNotIn("data", undecodable)
        self.assertEqual(stop["data"]["attempted"], 2)
