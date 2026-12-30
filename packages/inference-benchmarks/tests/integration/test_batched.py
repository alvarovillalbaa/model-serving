"""T2 paired buffered groups over real pipes and defensive offline replay."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from inference_benchmarks.batched import WORKLOAD_SCHEMA, capture_groups, compare_group_captures


FIXTURE = """
from hashlib import sha256
import json, sys, time

mode, fault = sys.argv[1:]
serial, batched = 'model-serving.jsonl-response/v1', 'model-serving.jsonl-batch-response/v1'
server_id = 'scripted-' + mode
identity = {'model_sha256':'a'*64,'tokenizer_sha256':'b'*64,'backend_sha256':'c'*64,
            'max_requests':128,'max_output_tokens':8,'context_tokens':32,
            'profile':'portable-cpu-jsonl' + ('-batch' if mode == 'batch' else '') + '/v1'}
if mode == 'batch':
    identity['max_batch_items'] = 4
if fault == 'wrong_backend':
    identity['backend_sha256'] = 'd'*64
target_id = sha256((json.dumps(identity,sort_keys=True,separators=(',',':'))+'\\n').encode()).hexdigest()
print(json.dumps(dict(identity,schema='model-serving.jsonl-ready/v1',status='ready',server_id=server_id,
                      target_id=target_id)),flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    grouped = msg['operation'] == 'chat_batch'
    frame = {'id':msg['id'],'server_id':server_id,'schema':batched if grouped else serial,'outcome':'success'}
    if msg['operation'] == 'stop':
        print(json.dumps(dict(frame,data={'status':'stopped'})),flush=True)
        break
    requests = msg['request'] if grouped else [msg['request']]
    if any(request.get('case') == 'timeout' for request in requests):
        time.sleep(10)
    if any(request.get('case') == 'fail' for request in requests):
        print(json.dumps(dict(frame,outcome='error',error={'code':'invalid_request','message':'fixture error'})),flush=True)
        continue
    items = []
    for r in requests:
        n = r['max_tokens']
        token = r.get('token',65)
        if fault == 'different_output' and r.get('affected'):
            token = 90
        items.append({'object':'chat.completion','model':'a'*64,'usage':{'prompt_tokens':5,
          'completion_tokens':n,'total_tokens':n+5},'token_ids':[token]*n,
          'choices':[{'index':0,'finish_reason':'length','message':{'role':'assistant','content':chr(token)*n}}]})
    timing = {'execution_ns':1,'first_token_ns':None}
    frame['data'] = dict(items=items,timing=timing) if grouped else dict(items[0],timing=timing)
    if fault in ('frame_at_limit', 'frame_over_limit'):
        def wire():
            return (json.dumps(frame,ensure_ascii=False,separators=(',',':'))+'\\n').encode('utf-8')
        message = items[0]['choices'][0]['message']
        message['content'] = ''
        size = 8192 if fault == 'frame_at_limit' else 8193
        pairs, last_byte = divmod(size - len(wire()), 2)
        message['content'] = 'é' * pairs + 'x' * last_byte
        assert len(wire()) == size
        sys.stdout.buffer.write(wire())
        sys.stdout.buffer.flush()
        continue
    print(json.dumps(frame),flush=True)
"""


def workload(*groups, warmup=None, timeout=1000):
    return {"schema": WORKLOAD_SCHEMA, "workload_id": "fixture", "model_sha256": "a" * 64,
            "tokenizer_sha256": "b" * 64, "eos_token_id": 259, "timeout_ms": timeout,
            "startup_timeout_ms": 15_000,
            "warmup": warmup, "groups": [{"id": f"g{i}", "requests": list(group)} for i, group in enumerate(groups)]}


def worker(mode, fault=""):
    return [sys.executable, "-I", "-B", "-c", FIXTURE, mode, fault]


class BatchBenchmarkTests(unittest.TestCase):
    def test_optional_completion_replay_checks_warmups_and_each_successful_lane(self):
        work = workload([{"max_tokens": 2}, {"max_tokens": 1, "token": 66}], warmup=[{"max_tokens": 1}])
        captures = [capture_groups(work, worker(mode), mode=mode) for mode in ("serial", "batch")]
        observed = []

        def replay(request, tokens, context_tokens):
            observed.append((request, tokens, context_tokens))
            return 5, bytes(tokens).decode()

        baseline = compare_group_captures(work, *captures)
        self.assertEqual(compare_group_captures(work, *captures, replay_completion=replay), baseline)
        self.assertEqual([(tokens, context) for _, tokens, context in observed],
                         [((65,), 32), ((65, 65), 32), ((66,), 32)] * 2)
        self.assertEqual([request for request, _, _ in observed],
                         (work["warmup"] + work["groups"][0]["requests"]) * 2)
        for bad_replay, error in ((lambda *args: (True, "A"), "prompt count"),
                                  (lambda *args: (5, ""), "buffered text")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compare_group_captures(work, *captures, replay_completion=bad_replay)
        with self.assertRaisesRegex(ValueError, "completion replayer"):
            compare_group_captures(work, *captures, replay_completion=True)

    def test_group_success_requires_the_explicit_request_model_to_match(self):
        for mode in ("serial", "batch"):
            with self.subTest(mode=mode):
                work = workload([{"max_tokens": 1, "model": "a" * 64}, {"max_tokens": 1}])
                captured = capture_groups(work, worker(mode), mode=mode)
                self.assertEqual(len(captured["groups"]), 1)
                work["groups"][0]["requests"][0]["model"] = "f" * 64
                with self.assertRaisesRegex(ValueError, "completion model or choice count differs"):
                    capture_groups(work, worker(mode), mode=mode)

    def test_group_clock_counts_queued_items_and_batch_frame_arrival(self):
        work = workload([{"max_tokens": 2}, {"max_tokens": 1, "token": 66}], warmup=[{"max_tokens": 1}])
        serial = capture_groups(work, worker("serial"), mode="serial")
        batch = capture_groups(work, worker("batch"), mode="batch")
        for report in (serial, batch):
            group = report["groups"][1]
            end = report["groups"][0]["transactions"][-1]["finished_ns"]
            group["offered_ns"] = end
            # Frozen intervals make the client-clock arithmetic independently checkable.
            for i, txn in enumerate(group["transactions"]):
                if report is serial:
                    txn.update(started_ns=end + i * 60 + 5, response_received_ns=end + (i + 1) * 60 - 1,
                               finished_ns=end + (i + 1) * 60)
                else:
                    txn.update(started_ns=end + 5, response_received_ns=end + 94, finished_ns=end + 95)
        result = compare_group_captures(work, serial, batch)
        self.assertEqual(result["coverage"], {"matched": 1, "different_output": 0, "non_success": 0})
        row, = result["groups"]
        self.assertEqual(row["item_completion_ns"], {"reference": [60, 120], "candidate": [95, 95]})
        self.assertEqual(row["group_completion_ns"], {"reference": 120, "candidate": 95, "candidate_minus_reference": -25})
        self.assertEqual(result["group_completion_ns"]["candidate_minus_reference"], {"samples": 1, "p50": -25, "p95": -25})
        for side in ("reference", "candidate"):
            self.assertTrue(result[side]["clean_shutdown"])
            self.assertEqual(result[side]["warmup_outcomes"], ["success"])

    def test_typed_rejections_and_different_outputs_are_retained_without_latency(self):
        work = workload([{"max_tokens": 1}, {"max_tokens": 1, "case": "fail"}],
                        [{"max_tokens": 1, "affected": True}], [{"max_tokens": 1}])
        serial = capture_groups(work, worker("serial"), mode="serial")
        batch = capture_groups(work, worker("batch", "different_output"), mode="batch")
        result = compare_group_captures(work, serial, batch)
        self.assertEqual(result["coverage"], {"matched": 1, "different_output": 1, "non_success": 1})
        failed, changed, matched = result["groups"]
        self.assertEqual((failed["reference_outcomes"], failed["candidate_outcomes"]), (["success", "error"], ["error", "error"]))
        self.assertNotIn("group_completion_ns", failed)
        self.assertNotIn("group_completion_ns", changed)
        self.assertIn("group_completion_ns", matched)

    def test_timeout_leaves_remaining_items_undispatched(self):
        work = workload([{"max_tokens": 1, "case": "timeout"}, {"max_tokens": 1}], [{"max_tokens": 1}], timeout=300)
        serial = capture_groups(work, worker("serial"), mode="serial")
        batch = capture_groups(work, worker("batch"), mode="batch")
        report = compare_group_captures(work, serial, batch)
        first, second = report["groups"]
        self.assertEqual(first["reference_outcomes"], ["timeout", "not_dispatched"])
        self.assertEqual(first["candidate_outcomes"], ["timeout", "timeout"])
        self.assertEqual(second["reference_outcomes"], ["not_dispatched"])
        self.assertEqual(report["group_completion_ns"]["candidate"]["samples"], 0)
        for side in (serial, batch):
            self.assertTrue(side["teardown"]["forced"])
            self.assertNotIn("response_received_ns", side["groups"][0]["transactions"][0])
            for offset in (-1, 0):
                with self.subTest(mode=side["mode"], offset=offset):
                    modified = deepcopy(side)
                    txn = modified["groups"][0]["transactions"][0]
                    txn["finished_ns"] = txn["started_ns"] + work["timeout_ms"] * 1_000_000 + offset
                    args = (modified, batch) if side is serial else (serial, modified)
                    if offset < 0:
                        with self.assertRaisesRegex(ValueError, "buffered timeout precedes its deadline"):
                            compare_group_captures(work, *args)
                        modified["schema"] = "inference-benchmarks.jsonl-batch-capture/v1"
                    self.assertEqual(compare_group_captures(work, *args)["groups"], report["groups"])
        forged_time = deepcopy(batch)
        txn = forged_time["groups"][0]["transactions"][0]
        txn["response_received_ns"] = txn["started_ns"]
        with self.assertRaisesRegex(ValueError, "transaction"):
            compare_group_captures(work, serial, forged_time)
        altered = deepcopy(batch)
        altered["teardown"]["stop"] = {"schema": "model-serving.jsonl-response/v1", "id": "#stop",
                                       "server_id": altered["ready"]["server_id"], "outcome": "error"}
        with self.assertRaisesRegex(ValueError, "stop response after a worker transport failure"):
            compare_group_captures(work, serial, altered)

    def test_replay_rejects_changed_workload_envelopes_usage_and_timestamps(self):
        work = workload([{"max_tokens": 1}, {"max_tokens": 2}])
        batch = capture_groups(work, worker("batch"), mode="batch")
        changed_workload = deepcopy(work)
        changed_workload["groups"][0]["requests"].reverse()
        with self.assertRaisesRegex(ValueError, "complete pinned workload"):
            compare_group_captures(changed_workload, batch, batch)
        for mutation, message in (
            (lambda r: r["groups"][0]["transactions"][0]["response"]["data"]["items"].pop(), "item count"),
            (lambda r: r["groups"][0]["transactions"][0]["response"]["data"]["items"][0]["usage"].update(total_tokens=0), "usage"),
            (lambda r: r["groups"][0]["transactions"][0]["response"].update(id="wrong"), "identity"),
            (lambda r: r["groups"][0]["transactions"][0].update(started_ns=0), "times overlap"),
            (lambda r: r["groups"][0]["transactions"].clear(), "omitted transactions"),
            (lambda r: r["ready"].update(context_tokens=64), "target ID"),
        ):
            forged = deepcopy(batch)
            mutation(forged)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare_group_captures(work, batch, forged)
        wrong_backend = capture_groups(work, worker("batch", "wrong_backend"), mode="batch")
        with self.assertRaisesRegex(ValueError, "backend or limits"):
            compare_group_captures(work, batch, wrong_backend)

    def test_live_and_replayed_success_respect_the_frame_byte_limit(self):
        work = workload([{"max_tokens": 1}])
        for mode in ("serial", "batch"):
            with self.subTest(mode=mode):
                exact = capture_groups(work, worker(mode, "frame_at_limit"), mode=mode)
                valid = compare_group_captures(work, exact, exact)
                self.assertEqual(valid["coverage"]["matched"], 1)
                archived = deepcopy(exact)
                response = archived["groups"][0]["transactions"][0]["response"]
                data = response["data"]
                item = data["items"][0] if mode == "batch" else data
                message = item["choices"][0]["message"]
                self.assertIn("é", message["content"])
                self.assertGreater(len(json.dumps(response, separators=(",", ":")).encode()) + 1, 8192)
                message["content"] += "x"
                self.assertEqual(len(json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode()) + 1,
                                 8193)
                failed = capture_groups(work, worker(mode, "frame_over_limit"), mode=mode)
                result = compare_group_captures(work, exact, failed)
                self.assertEqual(result["groups"][0]["candidate_outcomes"], ["error"])
                self.assertEqual(result["group_completion_ns"]["candidate"]["samples"], 0)
                with self.assertRaisesRegex(ValueError, "response exceeds JSONL frame byte limit"):
                    compare_group_captures(work, archived, archived)

    def test_replay_checks_the_full_typed_error_frame(self):
        work = workload([{"max_tokens": 1, "case": "fail"}])
        valid = capture_groups(work, worker("batch"), mode="batch")
        self.assertEqual(compare_group_captures(work, valid, valid)["coverage"]["non_success"], 1)
        altered = deepcopy(valid)
        altered["groups"][0]["transactions"][0]["response"]["error"]["message"] = "é" * 4096
        with self.assertRaisesRegex(ValueError, "response exceeds JSONL frame byte limit"):
            compare_group_captures(work, valid, altered)

    def test_replay_uses_decoded_response_time_for_success_and_typed_error(self):
        for mode in ("serial", "batch"):
            for outcome in ("success", "error"):
                with self.subTest(mode=mode, outcome=outcome):
                    request = {"max_tokens": 1, **({"case": "fail"} if outcome == "error" else {})}
                    work = workload([request])
                    captured = capture_groups(work, worker(mode), mode=mode)
                    self.assertEqual(captured["schema"], "inference-benchmarks.jsonl-batch-capture/v2")
                    group, = captured["groups"]
                    txn, = group["transactions"]
                    start = txn["started_ns"]
                    deadline = start + work["timeout_ms"] * 1_000_000
                    self.assertEqual(txn["response"]["outcome"], outcome)
                    self.assertLessEqual(start, txn["response_received_ns"])
                    self.assertLess(txn["response_received_ns"], deadline)
                    txn.update(response_received_ns=deadline - 1, finished_ns=deadline + 10)
                    result = compare_group_captures(work, captured, captured)
                    row, = result["groups"]
                    if outcome == "success":
                        self.assertEqual(row["item_completion_ns"]["candidate"], [deadline + 10 - group["offered_ns"]])
                    else:
                        self.assertEqual(row["status"], "non_success")
                    for value, message in ((deadline, "at or after the batch deadline"),
                                           (deadline + 1, "at or after the batch deadline"),
                                           (start - 1, "outside the recorded batch interval"),
                                           (deadline + 11, "outside the recorded batch interval"),
                                           (True, "response received time")):
                        txn["response_received_ns"] = value
                        with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                            compare_group_captures(work, captured, captured)
                    txn.pop("response_received_ns")
                    with self.assertRaisesRegex(ValueError, "transaction"):
                        compare_group_captures(work, captured, captured)
                    legacy = {**captured, "schema": "inference-benchmarks.jsonl-batch-capture/v1"}
                    self.assertEqual(compare_group_captures(work, legacy, legacy)["groups"], result["groups"])

    def test_cli_capture_and_replay_and_invalid_frame_limit(self):
        work = workload([{"max_tokens": 1}])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "workload.json"
            path.write_text(json.dumps(work), encoding="utf-8")
            command = [sys.executable, "-B", "-m", "inference_benchmarks.batched"]
            acquired = subprocess.run([*command, "capture", "batch", str(path), "--", *worker("batch")],
                                      capture_output=True, timeout=25)
            self.assertEqual(acquired.returncode, 0, acquired.stderr)
            archive = Path(temp) / "batch.json"
            archive.write_bytes(acquired.stdout)
            replay = subprocess.run([*command, "compare", str(path), str(archive), str(archive)],
                                    capture_output=True, timeout=25)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            self.assertEqual(json.loads(replay.stdout)["group_completion_ns"]["candidate_minus_reference"]["p50"], 0)
        oversized = workload([{"max_tokens": 1, "text": "x" * 5000}] * 2)
        with self.assertRaisesRegex(ValueError, "JSONL command frame"):
            capture_groups(oversized, ["never-start"], mode="batch")
