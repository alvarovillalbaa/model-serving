"""T2. Authored portable model on a real transient loopback port."""

from dataclasses import replace
from hashlib import sha256
from http.client import HTTPConnection
import json
from urllib.parse import urlsplit
import unittest

import model_architectures as models
import model_data
import model_tokenizers
from model_serving.worker import LocalWorker
from model_serving.http_chat import endpoint


def loaded(winner=65):
    tokenizer = model_tokenizers.train(["fixture"], max_merges=0)
    info = tokenizer.inspect()
    ref = {"revision": info["revision"], "sha256": info["artifact_sha256"]}
    params = models.make_parameters(263, 24, dimension=2)
    values = [0.] * len(params.values)
    values[models.parameter_sections(params)[-1].start + winner] = 1.
    raw = models.serialize_model(replace(params, values=tuple(values)), ref)
    return LocalWorker(raw, sha256(raw).hexdigest(), tokenizer.artifact_bytes(), ref["sha256"],
                       architecture=models, tokenizers=model_tokenizers, packing=model_data,
                       max_requests=2, backend="cpu-kv")


def send(binding, payload=None, **headers):
    url = urlsplit(binding["url"])
    client = HTTPConnection(url.hostname, url.port, timeout=2)
    try:
        if payload is None:
            client.request("GET", "/status")
        else:
            client.request("POST", url.path, payload, {"Content-Type": "application/json", **headers})
        result = client.getresponse()
        return result.status, json.loads(result.read())
    finally:
        client.close()


class LocalChat(unittest.TestCase):
    def test_context_reload_completion_and_limits(self):
        for winner in (65, 66):
            worker = loaded(winner)
            with endpoint(worker) as binding:
                self.assertEqual(send(binding), (200, {**binding, **worker.status()}))
                body = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2,
                        "model": binding["model_sha256"]}
                status, result = send(binding, json.dumps(body))
                self.assertEqual(status, 200)
                self.assertEqual(result["choices"][0]["message"]["content"], chr(winner) * 2)
                self.assertEqual(result["usage"]["completion_tokens"], 2)
                self.assertEqual(send(binding, json.dumps({**body, "stream": True}))[0], 400)
                self.assertEqual(send(binding, json.dumps(body))[0], 429)
            self.assertEqual(worker.state, "stopped")
            with self.assertRaises(OSError):
                send(binding)

    def test_reject_transport_before_inference(self):
        worker = loaded()
        with endpoint(worker) as binding:
            self.assertEqual(send(binding, b"x" * 8193)[0], 413)
            self.assertEqual(send(binding, b'{"model":"a","model":"b"}')[0], 400)
            self.assertEqual(send(binding, b"{}", Origin="http://example.org")[0], 403)
            self.assertEqual(send(binding, b"{}", Host="other")[0], 403)
            self.assertEqual(worker.attempted, 0)
