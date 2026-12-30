"""T2 actual greedy generation, event framing and pipe flush ordering."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import model_architectures as architecture
import model_data as packing
from model_serving.streaming import STREAM_SCHEMA, StreamingWorker, serve
from model_serving.worker import json_bytes
import model_tokenizers as tokenizers


def chat(identifier, maximum=2, *, stream=True):
    return {"id": identifier, "operation": "chat",
            "request": {"messages": [{"role": "user", "content": "?"}], "max_tokens": maximum, "stream": stream}}


def fixture(winner):
    tokenizer = tokenizers.train(["fixture"], max_merges=0)
    info = tokenizer.inspect()
    params = architecture.make_parameters(263, 24, dimension=2)
    weights = [0.0] * len(params.values)
    weights[architecture.parameter_sections(params)[-1].start + winner] = 1.0
    model = architecture.serialize_model(replace(params, values=tuple(weights)),
        {"revision": info["revision"], "sha256": info["artifact_sha256"]})
    return model, tokenizer.artifact_bytes()


def worker(winner, limit=4, backend="cpu-reference"):
    model, tokenizer = fixture(winner)
    return StreamingWorker(model, sha256(model).hexdigest(), tokenizer, sha256(tokenizer).hexdigest(),
                           architecture=architecture, tokenizers=tokenizers, packing=packing,
                           max_requests=limit, backend=backend)


class StreamingWorkerTests(unittest.TestCase):
    def test_each_token_is_flushed_before_computing_the_following_token(self):
        target = worker(65)
        flushes = []
        generated_at = []
        original = architecture.generate

        class Sink(BytesIO):
            def flush(self):
                flushes.append(json.loads(self.getvalue().splitlines()[-1]))

        def generate(*args, **kwargs):
            generated_at.append(len(flushes))
            return original(*args, **kwargs)

        requests = BytesIO(json_bytes(chat("s")) + json_bytes({"id": "stop", "operation": "stop"}))
        with patch.object(architecture, "generate", side_effect=generate):
            serve(target, requests, Sink())
        ready, first, second, terminal, stop = flushes
        self.assertEqual(generated_at, [1, 2])
        self.assertEqual(ready["stream_protocol"], STREAM_SCHEMA)
        self.assertEqual([first["text_delta"], second["text_delta"]], ["A", "A"])
        self.assertEqual(terminal["data"]["choices"][0]["message"]["content"], "AA")
        self.assertEqual(stop["data"]["status"], "stopped")

    def test_kv_path_prefills_once_and_waits_for_each_token_flush(self):
        target = worker(65, backend="cpu-kv")
        flushes, observed = [], []
        original = architecture.KVDecoder.append

        class Sink(BytesIO):
            def flush(self):
                flushes.append(json.loads(self.getvalue().splitlines()[-1]))

        def append(decoder, token):
            observed.append((decoder.length, len(flushes)))
            return original(decoder, token)

        commands = BytesIO(json_bytes(chat("first")) + json_bytes(chat("second")))
        with patch.object(architecture.KVDecoder, "append", append):
            serve(target, commands, Sink())
        self.assertEqual(observed, [(i, 1) for i in range(5)] + [(5, 2)]
                         + [(i, 4) for i in range(5)] + [(5, 5)])
        self.assertEqual([frame["data"]["token_ids"] for frame in flushes
                          if frame.get("event") == "terminal"], [[65, 65], [65, 65]])

    def test_kv_launch_requires_the_architecture_api(self):
        with patch.object(architecture, "iter_generate", None):
            with self.assertRaisesRegex(ValueError, "requires an architecture"):
                worker(65, backend="cpu-kv")
            self.assertEqual(worker(65).ready()["status"], "ready")

    def test_terminal_eos_counts_one_token_and_no_text(self):
        session = worker(259)
        token, final = list(session.frames(chat("eos")))
        self.assertTrue(token["eos"])
        self.assertEqual(token["text_delta"], "")
        self.assertEqual(final["emitted_tokens"], 1)
        self.assertEqual(final["data"]["usage"]["completion_tokens"], 1)
        self.assertEqual(final["data"]["choices"][0]["finish_reason"], "stop")

    def test_partial_utf8_error_remains_recoverable_and_charged_to_budget(self):
        session = worker(195, limit=2)
        token, terminal = list(session.frames(chat("partial", maximum=1)))
        self.assertEqual((token["token_id"], token["text_delta"]), (195, ""))
        self.assertEqual((terminal["outcome"], terminal["emitted_tokens"], terminal["error"]["code"]),
                         ("error", 1, "model_output_error"))
        invalid, = session.frames(chat("invalid", maximum=9))
        self.assertEqual((invalid["error"]["code"], invalid["emitted_tokens"]), ("invalid_request", 0))
        exhausted, = session.frames(chat("over"))
        self.assertEqual((exhausted["error"]["code"], exhausted["emitted_tokens"]), ("unavailable", 0))

    def test_explicit_streaming_cli_and_nonstreaming_request_share_greedy_sequence(self):
        with TemporaryDirectory() as scope:
            model, tokenizer = fixture(65)
            model_file, tokenizer_file = Path(scope) / "model", Path(scope) / "tokenizer"
            model_file.write_bytes(model)
            tokenizer_file.write_bytes(tokenizer)
            run = subprocess.run([
                sys.executable, "-B", "-m", "model_serving.streaming", "--backend", "cpu-reference",
                "--model", str(model_file), "--model-sha256", sha256(model).hexdigest(),
                "--tokenizer", str(tokenizer_file), "--tokenizer-sha256", sha256(tokenizer).hexdigest(),
            ], input=json_bytes(chat("full", stream=False)) + json_bytes(chat("stream")),
                capture_output=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        _, full, *events, terminal = map(json.loads, run.stdout.splitlines())
        self.assertEqual(full["data"]["token_ids"], [event["token_id"] for event in events])
        self.assertEqual(full["data"]["choices"], terminal["data"]["choices"])
        self.assertEqual(full["data"]["usage"], terminal["data"]["usage"])
