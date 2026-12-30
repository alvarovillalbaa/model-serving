"""T2 the capture CLI's file, process and output contract."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .test_capture import FIXTURE, row, workload


class CaptureCliTests(unittest.TestCase):
    def run_cli(self, root, value):
        path = root / "workload.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        source = Path(find_spec("inference_benchmarks").origin).resolve().parents[1]
        return subprocess.run([sys.executable, "-B", "-S", "-m", "inference_benchmarks.capture",
                               str(path), "--", sys.executable, "-I", "-B", "-c", FIXTURE],
                              cwd=root, env={"PYTHONPATH": str(source)},
                              capture_output=True, timeout=25)

    def test_actual_entrypoint_returns_raw_capture_and_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            observed = self.run_cli(Path(folder), workload(row("one"), row("not-started"), workers=1))
        self.assertEqual(observed.returncode, 0, observed.stderr)
        report = json.loads(observed.stdout)
        self.assertEqual(report["schema"], "inference-benchmarks.jsonl-capture/v1")
        self.assertEqual(report["summary"]["counts"]["success"], 1)
        self.assertEqual(report["summary"]["counts"]["not_dispatched"], 1)
        self.assertEqual(report["observations"]["one"]["response"]["id"], "one")
        self.assertEqual(report["teardown"][0]["exit_code"], 0)

    def test_invalid_workload_emits_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as folder:
            observed = self.run_cli(Path(folder), workload(row("one"), workers=0))
        self.assertEqual(observed.returncode, 1)
        self.assertEqual(observed.stdout, b"")
        self.assertIn(b"workers must be an integer", observed.stderr)

    def test_conflicting_usage_is_preserved_as_an_error_in_the_json_report(self):
        request = row("conflict")
        request["request"]["token_ids"] = [195, 169]
        with tempfile.TemporaryDirectory() as folder:
            observed = self.run_cli(Path(folder), workload(request, workers=1))
        self.assertEqual(observed.returncode, 0, observed.stderr)
        report = json.loads(observed.stdout)
        self.assertEqual(report["summary"]["tokens"], {"successful": 0, "observed_partial": 0})
        self.assertEqual(report["summary"]["counts"]["error"], 1)
        self.assertEqual(report["summary"]["counts"]["unknown_token_counts"], 1)
        evidence = report["observations"]["conflict"]
        self.assertEqual(evidence["response"]["data"], {"usage": {"completion_tokens": 3}, "token_ids": [195, 169]})
        self.assertIn("differ from reported usage", evidence["transport_error"])
