"""T2 checks for file decoding, exact byte provenance, and CLI failure."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTests(unittest.TestCase):
    def run_cli(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            if payload is not None:
                path.write_bytes(payload)
            return subprocess.run(
                [sys.executable, "-B", "-m", "inference_benchmarks", str(path)],
                capture_output=True, timeout=10,
            )

    def test_cli_binds_exact_input_bytes_and_emits_one_json_result(self):
        payload = b"""{
          "schema":"inference-benchmarks.observation-ledger/v1",
          "target_id":"fixture","workload_id":"empty","token_count_rule":"authored",
          "window":{"start_ns":0,"end_ns":20},"requests":[]
        }\n"""
        first = self.run_cli(payload)
        repeated = self.run_cli(payload)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stderr, b"")
        self.assertEqual(first.stdout, repeated.stdout)
        self.assertEqual(len(first.stdout.splitlines()), 1)
        report = json.loads(first.stdout)
        self.assertEqual(report["schema"], "inference-benchmarks.observation-summary/v1")
        self.assertEqual(report["ledger_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(report["counts"]["offered"], 0)
        alternate = json.loads(self.run_cli(payload + b"\n").stdout)
        self.assertNotEqual(alternate.pop("ledger_sha256"), report.pop("ledger_sha256"))
        self.assertEqual(alternate, report)

    def test_malformed_missing_and_ambiguous_ledgers_emit_no_stdout(self):
        for payload, expected in (
            (None, b"capture.json"),
            (b"{", b"Expecting"),
            (b"\xff", b"utf-8"),
            (b'{"window":{"end_ns":1,"end_ns":2}}', b"duplicate JSON field"),
            (b"{}", b"ledger must be"),
        ):
            with self.subTest(payload=payload):
                result = self.run_cli(payload)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, b"")
                self.assertIn(expected, result.stderr)
