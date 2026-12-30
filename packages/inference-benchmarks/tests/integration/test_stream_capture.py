"""T2 client deadline and malformed stream checks against actual pipes."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from inference_benchmarks.capture import capture
from inference_benchmarks.matched import capture_pinned_stream, compare_stream_captures


MODEL = "a" * 64
STREAM = "model-serving.jsonl-stream/v2"
FAKE = r"""
import json, sys, time
from uuid import uuid4
from os import _exit
model = 'a' * 64
server = uuid4().hex
stream = 'model-serving.jsonl-stream/v2'
def emit(value):
    print(json.dumps(value), flush=True)
ready = {'schema':'model-serving.jsonl-ready/v1','status':'ready','target_id':'b'*64,
         'server_id':server,'model_sha256':model}
if sys.argv[1] != 'legacy':
    ready.update(stream_protocol=stream, max_output_tokens=8, eos_token_id=259)
if sys.argv[1] == 'context':
    ready.update(context_tokens=32)
emit(ready)
for line in sys.stdin:
    command = json.loads(line)
    request_id = command['id']
    if command['operation'] == 'stop':
        emit({'schema':'model-serving.jsonl-response/v1','id':request_id,'server_id':server,
              'outcome':'success','data':{'status':'stopped'}})
        break
    behavior = command['request']['behavior']
    common = dict(schema=stream, id=request_id, server_id=server)
    if behavior == 'no-prefix':
        time.sleep(8)
        continue
    if behavior == 'typed':
        emit(dict(common, event='terminal', outcome='error', emitted_tokens=0,
                  error={'code':'invalid_request','message':'authored error'}))
        continue
    eos = behavior == 'eos' or behavior.startswith('prompt-')
    token = dict(common, event='token', index=0, token_id=259 if eos else 65,
                 text_delta='' if eos else 'A', eos=eos)
    emit(token)
    if behavior == 'timeout':
        time.sleep(8)
        continue
    if behavior == 'closed':
        _exit(17)
    if behavior.startswith('typed-after-token:'):
        emit(dict(common, event='terminal', outcome='error', emitted_tokens=1,
                  error={'code':behavior.split(':', 1)[1],'message':'authored error after token'}))
        continue
    if behavior in ('duplicate','wrong-id','too-many'):
        index = 1 if behavior == 'too-many' else 0
        emit(dict(token, index=index, id='another' if behavior == 'wrong-id' else request_id))
        continue
    data = {'object':'chat.completion','model':model,'token_ids':[token['token_id']],
            'choices':[{'index':0,'message':{'role':'assistant','content':token['text_delta']},
                        'finish_reason':'stop' if eos else 'length'}],
            'usage':{'prompt_tokens':5,'completion_tokens':1,'total_tokens':6},
            'timing':{'first_token_elapsed_ns':10000000000,'stream_elapsed_ns':10000000001}}
    if behavior == 'wrong-usage': data['usage']['completion_tokens'] = 0
    if behavior == 'wrong-text': data['choices'][0]['message']['content'] = 'wrong'
    if behavior.startswith('prompt-'):
        prompt = int(behavior.removeprefix('prompt-'))
        data['usage'].update(prompt_tokens=prompt, total_tokens=prompt+1)
    emit(dict(common, event='terminal', outcome='success',
              emitted_tokens=2 if behavior == 'wrong-count' else 1, data=data))
"""


def workload(behavior, later=None):
    def row(name, mode, offset):
        return {"request_id": name, "offset_ns": offset,
                "request": {"stream": True, "max_tokens": 1, "behavior": mode}}
    return {"schema": "inference-benchmarks.jsonl-stream-workload/v2", "workload_id": behavior,
            "expected_model_sha256": MODEL, "workers": 1, "timeout_ms": 2000,
            "startup_timeout_ms": 15_000,
            "warmup": None, "requests": [row("first", behavior, 0)] +
            ([row("later", later, 900_000_000)] if later else [])}


class StreamCaptureTests(unittest.TestCase):
    def run_stream(self, behavior, later=None):
        return capture(workload(behavior, later), [sys.executable, "-I", "-S", "-B", "-c", FAKE, "stream"])

    def test_pinned_capture_cli_can_compare_two_processes_with_the_same_target(self):
        program = FAKE.replace("emit(ready)", "ready.update(tokenizer_sha256='c'*64, backend_sha256='d'*64, "
                               "context_tokens=32)\nemit(ready)")
        plan = workload("ok")
        with TemporaryDirectory() as directory:
            source = Path(directory) / "workload.json"
            source.write_text(json.dumps(plan), encoding="utf-8")
            command = [sys.executable, "-B", "-m", "inference_benchmarks.matched", "capture",
                       str(source), "--", sys.executable, "-I", "-S", "-B", "-c", program, "stream"]
            outputs = [subprocess.run(command, capture_output=True, timeout=25) for _ in range(2)]
        for reply in outputs:
            self.assertEqual(reply.returncode, 0, reply.stderr)
        reports = [json.loads(reply.stdout) for reply in outputs]
        result = compare_stream_captures(plan, *reports, expected_tokenizer_sha256="c"*64)
        self.assertEqual(result["coverage"]["matched"], 1)
        self.assertEqual(result["reference"]["target_id"], result["candidate"]["target_id"])
        self.assertEqual(result["latency_ns"]["first_to_last_token"]["reference"]["samples"], 0)

    def test_stream_success_cannot_answer_for_a_conflicting_requested_model(self):
        program = FAKE.replace("emit(ready)", "ready.update(tokenizer_sha256='c'*64, backend_sha256='d'*64)\nemit(ready)")
        argv = [sys.executable, "-I", "-S", "-B", "-c", program, "context"]
        plan = workload("ok")
        plan["requests"][0]["request"]["model"] = MODEL
        original = capture_pinned_stream(plan, argv)
        self.assertEqual(original["capture"]["ledger"]["requests"][0]["outcome"], "success")

        changed = deepcopy(plan)
        changed["requests"][0]["request"]["model"] = "f" * 64
        result = capture(changed, argv)
        ledger_row, = result["ledger"]["requests"]
        self.assertEqual((ledger_row["outcome"], ledger_row["output_tokens"]), ("error", 1))
        self.assertEqual(result["summary"]["tokens"], {"successful": 0, "observed_partial": 1})
        self.assertTrue(result["teardown"][0]["forced"])

        raw = json.dumps(changed, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        forged = {**original, "workload_sha256": sha256(raw).hexdigest()}
        with self.assertRaisesRegex(ValueError, "invalid successful stream terminal"):
            compare_stream_captures(changed, forged, forged, expected_tokenizer_sha256="c" * 64)

    def test_first_token_uses_client_clock_and_eos_has_no_text_timestamp(self):
        for mode, expected_text in (("ok", "A"), ("eos", "")):
            with self.subTest(mode=mode):
                report = self.run_stream(mode)
                row, = report["ledger"]["requests"]
                observation = report["observations"]["first"]
                event, = observation["token_events"]
                self.assertEqual(row["outcome"], "success")
                self.assertEqual(row["first_token_ns"], event["received_ns"])
                self.assertLessEqual(row["first_token_ns"], observation["terminal_received_ns"])
                actual = row["first_token_ns"] - row["started_ns"]
                self.assertEqual(report["summary"]["time_to_first_token_ns"]["p50"], actual)
                self.assertLess(actual, 2_000_000_000)
                self.assertEqual(event["frame"]["text_delta"], expected_text)
                self.assertEqual(observation["first_text_ns"], row["first_token_ns"] if expected_text else None)
                self.assertEqual(report["teardown"][0]["exit_code"], 0)
                self.assertFalse(report["teardown"][0]["forced"])

    def test_timeout_after_prefix_reports_partial_and_retires_worker(self):
        report = self.run_stream("timeout")
        row, = report["ledger"]["requests"]
        self.assertEqual((row["outcome"], row["output_tokens"]), ("timeout", 1))
        self.assertIsNotNone(row["first_token_ns"])
        self.assertEqual(report["summary"]["tokens"], {"successful": 0, "observed_partial": 1})
        self.assertEqual(report["summary"]["time_to_first_token_ns"]["samples"], 0)
        self.assertTrue(report["teardown"][0]["forced"])

    def test_timeout_before_first_token_remains_unknown(self):
        report = self.run_stream("no-prefix")
        row, = report["ledger"]["requests"]
        self.assertEqual((row["outcome"], row["output_tokens"], row["first_token_ns"]), ("timeout", None, None))
        self.assertEqual(report["summary"]["counts"]["unknown_token_counts"], 1)

    def test_eof_after_token_reports_partial_without_inventing_a_terminal(self):
        report = self.run_stream("closed")
        row, = report["ledger"]["requests"]
        self.assertEqual((row["outcome"], row["output_tokens"]), ("error", 1))
        self.assertEqual(report["teardown"][0]["exit_code"], 17)
        self.assertNotIn("response", report["observations"]["first"])

    def test_malformed_frames_cannot_inflate_token_counts_or_pass(self):
        for mode in ("wrong-count", "wrong-usage", "wrong-text", "duplicate", "wrong-id", "too-many"):
            with self.subTest(mode=mode):
                report = self.run_stream(mode)
                row, = report["ledger"]["requests"]
                self.assertEqual((row["outcome"], row["output_tokens"]), ("error", 1))
                self.assertEqual(len(report["observations"]["first"]["token_events"]), 1)
                self.assertTrue(report["teardown"][0]["forced"])

    def test_early_eos_does_not_validate_a_success_outside_the_worker_budget(self):
        cases = (
            ("stream", "eos", 8, None),
            ("stream", "eos", 9, "worker output limit"),
            ("context", "prompt-28", 4, None),
            ("context", "prompt-29", 4, "reserved output exceeds worker context"),
            ("stream", "prompt-29", 4, None),
            ("context", "prompt-0", 4, "terminal usage"),
        )
        for ready_mode, behavior, maximum, error in cases:
            with self.subTest(ready=ready_mode, behavior=behavior, maximum=maximum):
                plan = workload(behavior)
                plan["requests"][0]["request"]["max_tokens"] = maximum
                report = capture(plan, [sys.executable, "-I", "-S", "-B", "-c", FAKE, ready_mode])
                row, = report["ledger"]["requests"]
                observation = report["observations"]["first"]
                self.assertEqual(row["output_tokens"], 1)
                self.assertTrue(observation["token_events"][0]["frame"]["eos"])
                if error is None:
                    self.assertEqual(row["outcome"], "success")
                    self.assertEqual(report["summary"]["tokens"], {"successful": 1, "observed_partial": 0})
                else:
                    self.assertEqual(row["outcome"], "error")
                    self.assertIn(error, observation["transport_error"])
                    self.assertNotIn("response", observation)
                    self.assertEqual(report["summary"]["tokens"], {"successful": 0, "observed_partial": 1})
                    self.assertEqual(report["summary"]["completion_latency_ns"]["samples"], 0)
                    self.assertTrue(report["teardown"][0]["forced"])

    def test_typed_error_has_known_zero_and_worker_can_continue(self):
        report = self.run_stream("typed", later="ok")
        error, success = report["ledger"]["requests"]
        self.assertEqual((error["outcome"], error["output_tokens"]), ("error", 0))
        self.assertEqual(success["outcome"], "success")
        self.assertFalse(report["teardown"][0]["forced"])

    def test_terminal_error_must_be_compatible_with_the_request_and_token_prefix(self):
        for code, maximum, settled in (("invalid_request", 1, False), ("unavailable", 1, False),
                                       ("model_output_error", 9, False), ("model_output_error", 1, True)):
            with self.subTest(code=code, maximum=maximum):
                plan = workload(f"typed-after-token:{code}")
                plan["requests"][0]["request"]["max_tokens"] = maximum
                report = capture(plan, [sys.executable, "-I", "-S", "-B", "-c", FAKE, "stream"])
                row, = report["ledger"]["requests"]
                self.assertEqual((row["outcome"], row["output_tokens"]), ("error", 1))
                observation = report["observations"]["first"]
                self.assertEqual(len(observation["token_events"]), 1)
                self.assertEqual("response" in observation, settled)
                if not settled:
                    self.assertIn("terminal error contradicts", observation["transport_error"])
                    self.assertTrue(report["teardown"][0]["forced"])

    def test_capability_required_and_stream_request_explicit(self):
        argv = [sys.executable, "-I", "-S", "-B", "-c", FAKE, "legacy"]
        with self.assertRaisesRegex(ValueError, "stream capability"):
            capture(workload("ok"), argv)
        invalid = workload("ok")
        invalid["requests"][0]["request"]["stream"] = False
        with self.assertRaisesRegex(ValueError, "require stream=true"):
            capture(invalid, argv)
