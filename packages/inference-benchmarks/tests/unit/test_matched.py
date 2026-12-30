"""T1 transport receipts with hand-calculated paired intervals and controls."""

from codecs import getincrementaldecoder
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from inference_benchmarks import summarize_ledger
from inference_benchmarks.matched import CAPTURE_SCHEMA, compare_stream_captures

MODEL, TOKENIZER = "a" * 64, "b" * 64
STREAM = "model-serving.jsonl-stream/v2"


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def workload(count):
    request = {"max_tokens": 2, "stream": True, "messages": [{"role": "user", "content": "prompt"}]}
    return {"schema": "inference-benchmarks.jsonl-stream-workload/v2", "workload_id": "sample",
            "expected_model_sha256": MODEL, "workers": 1, "timeout_ms": 100, "warmup": request,
            "requests": [{"request_id": f"r{i}", "offset_ns": i * 200, "request": request}
                         for i in range(count)]}


def capture(work, durations, target="c", *, clock_origin=1000, changed=None, failed=None, dropped=None):
    target_id, server = target * 64, f"instance-{target}"
    ready = {"schema": "model-serving.jsonl-ready/v1", "status": "ready", "target_id": target_id,
             "server_id": server, "model_sha256": MODEL, "tokenizer_sha256": TOKENIZER,
             "backend_sha256": target_id, "eos_token_id": 259, "max_output_tokens": 8,
             "context_tokens": 32, "stream_protocol": STREAM}
    workers = [ready, *(dict(ready, server_id=f"{server}-{i}") for i in range(1, work["workers"]))]
    warmups = len(workers) if work["warmup"] is not None else 0
    observations, rows = {}, []
    for i, length in enumerate((50,) * warmups + durations, start=-warmups):
        request_id = f"r{i}" if i >= 0 else f"#warmup/{i + warmups}"
        instance = server if i >= 0 else workers[i + warmups]["server_id"]
        offered = clock_origin + i * 200
        start = offered + 10
        row = {"request_id": request_id, "phase": "measurement" if i >= 0 else "warmup",
               "offered_ns": offered, "started_ns": start, "finished_ns": start + length,
               "outcome": "success", "output_tokens": 2, "first_token_ns": start + 2}
        rows.append(row)
        if request_id == dropped:
            row.update(outcome="not_dispatched", started_ns=None, finished_ns=None,
                       output_tokens=None, first_token_ns=None)
            continue
        common = {"schema": STREAM, "id": request_id, "server_id": instance}
        last = start + length - 1
        token = 66 if request_id == changed else 65
        letters = chr(token)
        events = [
            {"received_ns": start + 2, "frame": {**common, "event": "token", "index": 0,
                                                 "token_id": token, "text_delta": letters, "eos": False}},
            {"received_ns": last, "frame": {**common, "event": "token", "index": 1,
                                             "token_id": 259, "text_delta": "", "eos": True}},
        ]
        observations[request_id] = {"server_id": instance, "token_events": events, "first_text_ns": start + 2}
        if request_id == failed:
            events.pop()
            observations[request_id]["transport_error"] = "authored timeout"
            row.update(outcome="timeout", output_tokens=1)
            continue
        observations[request_id].update(response={
            **common, "event": "terminal", "outcome": "success", "emitted_tokens": 2,
            "data": {"object": "chat.completion", "model": MODEL, "token_ids": [token, 259],
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": letters},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                     "timing": {"first_token_elapsed_ns": 1, "stream_elapsed_ns": 2}}},
            terminal_received_ns=row["finished_ns"])
    ledger = {"schema": "inference-benchmarks.observation-ledger/v1", "target_id": target_id,
              "workload_id": work["workload_id"], "token_count_rule": "client-validated-token-events/v2",
              "window": {"start_ns": clock_origin, "end_ns": clock_origin + 1000}, "requests": rows}
    stop = {"schema": "model-serving.jsonl-response/v1", "outcome": "success", "id": "#stop",
            "server_id": server, "data": {"status": "stopped"}}
    retired = observations[failed]["server_id"] if failed is not None else None
    teardown = [
        {"server_id": worker["server_id"], "forced": worker["server_id"] == retired,
         "exit_code": -15 if worker["server_id"] == retired else 0,
         "stop": None if worker["server_id"] == retired else dict(stop, server_id=worker["server_id"])}
        for worker in workers
    ]
    return {"schema": "inference-benchmarks.pinned-stream-capture/v1",
            "workload_sha256": sha256(raw(work)).hexdigest(),
            "capture": {"schema": "inference-benchmarks.jsonl-stream-capture/v2",
                        "ledger": ledger, "summary": summarize_ledger(ledger), "observations": observations,
                        "workers": workers, "teardown": teardown}}


def set_portable_quota(report, limit):
    fields = ("profile", "model_sha256", "tokenizer_sha256", "backend_sha256",
              "context_tokens", "max_output_tokens", "max_requests", "stream_protocol", "eos_token_id")
    for ready in report["workers"]:
        ready.update(profile="portable-cpu-jsonl-stream/v2", max_requests=limit)
        ready["target_id"] = sha256(raw({key: ready[key] for key in fields})).hexdigest()
    report["ledger"]["target_id"] = report["workers"][0]["target_id"]
    report["summary"] = summarize_ledger(report["ledger"])


def set_empty_terminal_error(report, request_id, code):
    row = next(row for row in report["ledger"]["requests"] if row["request_id"] == request_id)
    row.update(outcome="error", output_tokens=0, first_token_ns=None)
    observation = report["observations"][request_id]
    observation.update(token_events=[], first_text_ns=None)
    terminal = observation["response"]
    terminal.pop("data")
    terminal.update(outcome="error", emitted_tokens=0, error={"code": code, "message": "authored error"})


class MatchedTests(unittest.TestCase):
    def setUp(self):
        self.work = workload(3)
        self.left = capture(self.work, (100, 20, 30))
        self.right = capture(self.work, (100, 110, 40), "d", clock_origin=4500)

    def test_optional_text_decoder_replays_each_request_in_a_fresh_session(self):
        class Bytes:
            def __init__(self):
                self.decoder = getincrementaldecoder("utf-8")("strict")

            def feed(self, token):
                return self.decoder.decode(bytes([token]))

            def finish(self):
                return self.decoder.decode(b"", final=True)

        sessions = []

        def new_decoder():
            session = Bytes()
            sessions.append(session)
            return session

        # The second token reaches the requested limit without EOS.
        evidence = self.right["capture"]["observations"]["r0"]
        evidence["token_events"][-1]["frame"].update(token_id=66, text_delta="B", eos=False)
        terminal = evidence["response"]["data"]
        terminal["token_ids"][-1] = 66
        terminal["choices"][0].update(message={"role": "assistant", "content": "AB"}, finish_reason="length")
        plain = compare_stream_captures(self.work, self.left, self.right, expected_tokenizer_sha256=TOKENIZER)
        checked = compare_stream_captures(self.work, self.left, self.right, expected_tokenizer_sha256=TOKENIZER,
                                          new_text_decoder=new_decoder)
        self.assertEqual(checked, plain)
        self.assertEqual(len(sessions), 8)
        with self.assertRaisesRegex(ValueError, "decoder factory"):
            compare_stream_captures(self.work, self.left, self.right, expected_tokenizer_sha256=TOKENIZER,
                                    new_text_decoder=Bytes())

    def compare(self, right=None, *, work=None, tokenizer=TOKENIZER):
        return compare_stream_captures(work or self.work, self.left, right or self.right,
                                       expected_tokenizer_sha256=tokenizer)

    def test_pairs_use_per_request_deltas_not_the_difference_between_quantiles(self):
        self.right["capture"]["ledger"]["requests"].reverse()
        result = self.compare()
        metric = result["latency_ns"]["completion"]
        self.assertEqual(metric["reference"]["p50"], 30)
        self.assertEqual(metric["candidate"]["p50"], 100)
        self.assertEqual(metric["candidate_minus_reference"], {"samples": 3, "p50": 10, "p95": 90})
        self.assertEqual(result["latency_ns"]["first_token"]["candidate_minus_reference"]["p95"], 0)
        self.assertEqual(result["latency_ns"]["first_to_last_token"]["candidate_minus_reference"]["p50"], 10)
        self.assertEqual(result["reference"]["counts"]["warmup"], 1)
        self.assertEqual(result["coverage"], {"matched": 3, "different_output": 0, "non_success": 0})

    def test_changed_stream_partial_failure_and_drop_remain_explicit(self):
        result = self.compare(capture(self.work, (30, 40, 50), "d", changed="r0", failed="r1", dropped="r2"))
        self.assertEqual(result["coverage"], {"matched": 0, "different_output": 1, "non_success": 2})
        self.assertEqual([row["candidate_outcome"] for row in result["requests"]],
                         ["success", "timeout", "not_dispatched"])
        self.assertEqual(result["latency_ns"]["completion"]["candidate_minus_reference"],
                         {"samples": 0, "p50": None, "p95": None})

    def test_deadline_applies_to_decoded_frames_and_allows_later_validation_finish(self):
        work = workload(1)
        work["warmup"] = None
        duration = work["timeout_ms"] * 1_000_000
        for outcome in ("success", "error", "timeout"):
            for offset in (-1, 0, 1):
                with self.subTest(outcome=outcome, offset=offset):
                    envelope = capture(work, (50,), failed="r0" if outcome == "timeout" else None)
                    envelope["schema"] = "inference-benchmarks.pinned-stream-capture/v2"
                    report = envelope["capture"]
                    row, = report["ledger"]["requests"]
                    evidence = report["observations"]["r0"]
                    deadline = row["started_ns"] + duration
                    row["finished_ns"] = deadline + 10
                    if outcome == "timeout":
                        arrival = deadline + offset
                        evidence["token_events"][0]["received_ns"] = arrival
                        evidence["first_text_ns"] = row["first_token_ns"] = arrival
                    else:
                        evidence["token_events"][-1]["received_ns"] = deadline - 2
                        evidence["terminal_received_ns"] = deadline + offset
                        if outcome == "error":
                            row["outcome"] = "error"
                            frame = evidence["response"]
                            frame.pop("data")
                            frame.update(outcome="error", error={"code": "worker_error", "message": "fixture error"})
                    report["ledger"]["window"]["end_ns"] = row["finished_ns"] + 1
                    report["summary"] = summarize_ledger(report["ledger"])
                    if offset < 0:
                        result = compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)
                        self.assertEqual(result["coverage"]["matched" if outcome == "success" else "non_success"], 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "at or after the stream deadline"):
                            compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)

    def test_v2_timeout_requires_expiry_with_or_without_a_token_prefix(self):
        work = workload(1)
        work["warmup"] = None
        for keep_prefix in (True, False):
            for offset in (-1, 0, 1):
                with self.subTest(keep_prefix=keep_prefix, offset=offset):
                    envelope = capture(work, (50,), failed="r0")
                    envelope["schema"] = "inference-benchmarks.pinned-stream-capture/v2"
                    report = envelope["capture"]
                    row, = report["ledger"]["requests"]
                    deadline = row["started_ns"] + work["timeout_ms"] * 1_000_000
                    row["finished_ns"] = deadline + offset
                    if not keep_prefix:
                        row.update(output_tokens=None, first_token_ns=None)
                        report["observations"]["r0"].update(token_events=[], first_text_ns=None)
                    report["ledger"]["window"]["end_ns"] = deadline + 2
                    report["summary"] = summarize_ledger(report["ledger"])
                    if offset < 0:
                        with self.assertRaisesRegex(ValueError, "stream timeout precedes its deadline"):
                            compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)
                        envelope["schema"] = "inference-benchmarks.pinned-stream-capture/v1"
                    result = compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)
                    self.assertEqual(result["coverage"]["non_success"], 1)
                    self.assertEqual(result["candidate"]["tokens"]["observed_partial"], int(keep_prefix))

    def test_v1_capture_can_replay_without_an_exact_deadline_origin(self):
        work = workload(1)
        work["warmup"] = None
        envelope = capture(work, (50,))
        report = envelope["capture"]
        row, = report["ledger"]["requests"]
        row["finished_ns"] = row["started_ns"] + work["timeout_ms"] * 1_000_000 + 1
        report["observations"]["r0"]["terminal_received_ns"] = row["finished_ns"]
        report["ledger"]["window"]["end_ns"] = row["finished_ns"] + 1
        report["summary"] = summarize_ledger(report["ledger"])
        result = compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)
        self.assertEqual(result["coverage"]["matched"], 1)

    def test_replay_rejects_an_oversized_token_even_when_the_stream_times_out(self):
        candidate = capture(self.work, (30, 40, 50), "d", failed="r2")
        self.assertEqual(self.compare(candidate)["coverage"]["non_success"], 1)
        event, = candidate["capture"]["observations"]["r2"]["token_events"]
        event["frame"]["text_delta"] = "é" * 4096
        with self.assertRaisesRegex(ValueError, "token frame exceeds JSONL frame byte limit"):
            self.compare(candidate)

    def test_replay_checks_the_terminal_with_all_observed_text(self):
        candidate = deepcopy(self.right)
        observed = candidate["capture"]["observations"]["r0"]
        first, second = (entry["frame"] for entry in observed["token_events"])
        data = observed["response"]["data"]
        first["text_delta"] = "é" * 2050
        second.update(token_id=66, text_delta="é" * 2050, eos=False)
        data["token_ids"] = [65, 66]
        data["choices"][0].update(finish_reason="length",
                                  message={"role": "assistant", "content": first["text_delta"] + second["text_delta"]})
        self.assertLess(len(json.dumps(first, ensure_ascii=False, separators=(",", ":")).encode()) + 1, 8192)
        self.assertLess(len(json.dumps(second, ensure_ascii=False, separators=(",", ":")).encode()) + 1, 8192)
        with self.assertRaisesRegex(ValueError, "terminal frame exceeds JSONL frame byte limit"):
            self.compare(candidate)

    def test_bound_workload_and_tokenizer_prevent_cross_configuration_pairing(self):
        changed = deepcopy(self.work)
        changed["requests"][0]["request"]["messages"][0]["content"] = "other prompt"
        with self.assertRaisesRegex(ValueError, "pinned workload"):
            self.compare(work=changed)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.compare(tokenizer="0" * 64)
        self.right["capture"]["workers"][0]["context_tokens"] = 16
        with self.assertRaisesRegex(ValueError, "different stream capabilities"):
            self.compare()

    def test_portable_stream_target_binds_each_immutable_ready_field(self):
        candidate = deepcopy(self.right)
        report = candidate["capture"]
        set_portable_quota(report, 32)
        ready, = report["workers"]
        self.assertEqual(self.compare(candidate)["coverage"]["matched"], 3)
        ready["attempted"] = 0
        self.assertEqual(self.compare(candidate)["coverage"]["matched"], 3)

        for field, value in (("backend_sha256", "0" * 64), ("max_requests", 31), ("context_tokens", 31),
                             ("max_output_tokens", 7), ("eos_token_id", 260)):
            with self.subTest(field=field):
                changed = deepcopy(candidate)
                changed["capture"]["workers"][0][field] = value
                with self.assertRaisesRegex(ValueError, "portable worker target ID does not bind"):
                    self.compare(changed)
        for value in (None, True, 0):
            with self.subTest(max_requests=value):
                changed = deepcopy(candidate)
                changed["capture"]["workers"][0]["max_requests"] = value
                with self.assertRaisesRegex(ValueError, "portable worker max_requests"):
                    self.compare(changed)

    def test_portable_quota_counts_warmup_and_invalid_requests_on_both_envelope_versions(self):
        for schema in (self.right["schema"], CAPTURE_SCHEMA):
            with self.subTest(schema=schema):
                candidate = deepcopy(self.right)
                candidate["schema"] = schema
                report = candidate["capture"]
                set_empty_terminal_error(report, "#warmup/0", "invalid_request")
                set_empty_terminal_error(report, "r1", "unavailable")
                set_empty_terminal_error(report, "r2", "unavailable")
                report["ledger"]["requests"].reverse()
                set_portable_quota(report, 2)
                self.assertEqual(self.compare(candidate)["coverage"],
                                 {"matched": 1, "different_output": 0, "non_success": 2})
                for quota, message in ((1, "after its request quota was exhausted"),
                                       (3, "unavailable before its request quota was exhausted")):
                    with self.subTest(quota=quota):
                        set_portable_quota(report, quota)
                        with self.assertRaisesRegex(ValueError, message):
                            self.compare(candidate)

    def test_portable_quota_checks_partial_tokens_but_allows_transport_loss_without_evidence(self):
        candidate = capture(self.work, (30, 40, 50), "d", failed="r1", dropped="r2")
        report = candidate["capture"]
        set_portable_quota(report, 3)
        self.assertEqual(self.compare(candidate)["candidate"]["tokens"]["observed_partial"], 1)
        set_portable_quota(report, 2)
        with self.assertRaisesRegex(ValueError, "after its request quota was exhausted"):
            self.compare(candidate)
        row = next(row for row in report["ledger"]["requests"] if row["request_id"] == "r1")
        row.update(output_tokens=None, first_token_ns=None)
        report["observations"]["r1"].update(token_events=[], first_text_ns=None)
        report["summary"] = summarize_ledger(report["ledger"])
        self.assertEqual(self.compare(candidate)["candidate"]["counts"]["unknown_token_counts"], 1)

    def test_portable_quota_is_per_worker_and_excludes_undispatched_requests(self):
        work = dict(workload(3), workers=2)
        reference = capture(work, (30, 40, 50))
        candidate = capture(work, (30, 40, 50), "d", dropped="r1")
        report = candidate["capture"]
        server = report["workers"][1]["server_id"]
        observation = report["observations"]["r0"]
        observation["server_id"] = observation["response"]["server_id"] = server
        for token in observation["token_events"]:
            token["frame"]["server_id"] = server
        set_portable_quota(report, 2)
        result = compare_stream_captures(work, reference, candidate, expected_tokenizer_sha256=TOKENIZER)
        self.assertEqual(result["coverage"], {"matched": 2, "different_output": 0, "non_success": 1})

    def test_readback_checks_event_summary_and_shutdown(self):
        for field, error in (("summary", "supplied summary"), ("arrival", "outside the recorded"),
                             ("terminal", "terminal usage"), ("stop", "differs from its worker")):
            with self.subTest(field=field):
                right = deepcopy(self.right)
                report = right["capture"]
                observed = report["observations"]["r0"]
                if field == "summary":
                    report["summary"]["counts"]["offered"] += 1
                elif field == "arrival":
                    observed["token_events"][1]["received_ns"] = 0
                elif field == "terminal":
                    observed["response"]["data"]["usage"]["completion_tokens"] = 1
                else:
                    report["teardown"][0]["stop"]["server_id"] = "wrong"
                with self.assertRaisesRegex(ValueError, error):
                    self.compare(right)

    def test_success_must_fit_the_reserved_output_and_advertised_limits(self):
        for requested, prompt, error in ((4, 28, None), (4, 29, "reserved output exceeds worker context"),
                                          (9, 5, "worker output limit")):
            with self.subTest(requested=requested, prompt=prompt):
                work = workload(1)
                work["warmup"] = None
                work["requests"][0]["request"]["max_tokens"] = requested
                envelope = capture(work, (40,))
                usage = envelope["capture"]["observations"]["r0"]["response"]["data"]["usage"]
                usage.update(prompt_tokens=prompt, total_tokens=prompt + usage["completion_tokens"])
                if error is None:
                    result = compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)
                    self.assertEqual(result["coverage"]["matched"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        compare_stream_captures(work, envelope, envelope, expected_tokenizer_sha256=TOKENIZER)

    def test_invented_schedule_or_overlapping_single_worker_requests_fail(self):
        right = deepcopy(self.right)
        ledger = right["capture"]["ledger"]
        ledger["requests"][2]["offered_ns"] -= 1
        right["capture"]["summary"] = summarize_ledger(ledger)
        with self.assertRaisesRegex(ValueError, "before its scheduled offset"):
            self.compare(right)
        right = deepcopy(self.right)
        ledger = right["capture"]["ledger"]
        ledger["requests"][1]["finished_ns"] = ledger["requests"][2]["started_ns"] + 1
        right["capture"]["summary"] = summarize_ledger(ledger)
        with self.assertRaisesRegex(ValueError, "overlapping observations"):
            self.compare(right)

    def test_a_worker_cannot_serve_two_simultaneous_offers_even_with_disjoint_intervals(self):
        work = workload(2)
        sequential = capture(work, (30, 40))
        self.assertEqual(compare_stream_captures(work, sequential, sequential,
                                                 expected_tokenizer_sha256=TOKENIZER)["coverage"]["matched"], 2)

        work["requests"][1]["offset_ns"] = 0
        impossible = capture(work, (30, 40))
        report = impossible["capture"]
        ledger = report["ledger"]
        first, second = ledger["requests"][-2:]
        second["offered_ns"] = first["offered_ns"]
        self.assertLess(first["finished_ns"], second["started_ns"])
        report["summary"] = summarize_ledger(ledger)
        with self.assertRaisesRegex(ValueError, "workload prefix and worker roster order"):
            compare_stream_captures(work, impossible, impossible, expected_tokenizer_sha256=TOKENIZER)

    def test_a_worker_must_finish_its_previous_request_by_the_next_offer(self):
        work = workload(2)
        reference = capture(work, (30, 40))
        for schema in (reference["schema"], CAPTURE_SCHEMA):
            for offset in (-1, 0, 1):
                with self.subTest(schema=schema, finish_relative_to_offer=offset):
                    candidate = capture(work, (30, 40), "d")
                    candidate["schema"] = schema
                    report = candidate["capture"]
                    ledger = report["ledger"]
                    first, second = ledger["requests"][-2:]
                    first["finished_ns"] = second["offered_ns"] + offset
                    self.assertLess(first["finished_ns"], second["started_ns"])
                    ledger["requests"].reverse()
                    report["summary"] = summarize_ledger(ledger)
                    self.assertEqual(report["summary"]["peak_in_flight"], 1)
                    if offset > 0:
                        with self.assertRaisesRegex(ValueError, "worker was busy at the next offer"):
                            compare_stream_captures(work, reference, candidate, expected_tokenizer_sha256=TOKENIZER)
                    else:
                        result = compare_stream_captures(work, reference, candidate, expected_tokenizer_sha256=TOKENIZER)
                        self.assertEqual(result["coverage"]["matched"], 2)

    def test_transport_failure_retires_a_worker_before_any_later_dispatch(self):
        for outcome in ("timeout", "error"):
            with self.subTest(outcome=outcome):
                altered = capture(self.work, (30, 40, 50), "d", failed="r1")
                report = altered["capture"]
                ledger = report["ledger"]
                failed = next(row for row in ledger["requests"] if row["request_id"] == "r1")
                failed["outcome"] = outcome
                ledger["requests"].reverse()
                report["summary"] = summarize_ledger(ledger)
                with self.assertRaisesRegex(ValueError, "dispatch after a worker transport failure"):
                    self.compare(altered)

    def test_transport_failure_requires_shutdown_without_a_stop_response(self):
        candidate = capture(self.work, (30, 40, 50), "d", failed="r1", dropped="r2")
        teardown, = candidate["capture"]["teardown"]
        teardown.update(forced=False, exit_code=0)  # The process can exit before the client aborts it.
        self.assertEqual(self.compare(candidate)["candidate"]["clean_shutdowns"], 0)
        teardown["stop"] = self.right["capture"]["teardown"][0]["stop"]
        with self.assertRaisesRegex(ValueError, "stop response after a worker transport failure"):
            self.compare(candidate)

    def test_valid_terminal_error_can_be_followed_by_another_request(self):
        candidate = deepcopy(self.right)
        report = candidate["capture"]
        terminal = report["observations"]["r1"]["response"]
        terminal.pop("data")
        terminal.update(outcome="error", error={"code": "output_limit", "message": "authored error"})
        next(row for row in report["ledger"]["requests"] if row["request_id"] == "r1")["outcome"] = "error"
        report["summary"] = summarize_ledger(report["ledger"])
        result = self.compare(candidate)
        self.assertEqual(result["coverage"], {"matched": 2, "different_output": 0, "non_success": 1})
        self.assertEqual(result["candidate"]["clean_shutdowns"], 1)

    def test_each_declared_warmup_is_dispatched_to_its_worker_in_startup_order(self):
        work = dict(workload(1), workers=2)
        reference = capture(work, (30,))
        candidate = capture(work, (40,), "d")

        def compare(value):
            return compare_stream_captures(work, reference, value, expected_tokenizer_sha256=TOKENIZER)

        self.assertEqual(compare(candidate)["coverage"]["matched"], 1)
        for fault, error in (("duplicate worker", "assigned worker"), ("undispatched", "assigned worker"),
                             ("early offer", "startup order")):
            with self.subTest(fault=fault):
                altered = deepcopy(candidate)
                report = altered["capture"]
                ledger = report["ledger"]
                first, second, _ = ledger["requests"]
                observed = report["observations"]
                if fault == "duplicate worker":
                    evidence = observed[second["request_id"]]
                    server = observed[first["request_id"]]["server_id"]
                    evidence["server_id"] = evidence["response"]["server_id"] = server
                    for event in evidence["token_events"]:
                        event["frame"]["server_id"] = server
                elif fault == "undispatched":
                    second.update(outcome="not_dispatched", started_ns=None, finished_ns=None,
                                  output_tokens=None, first_token_ns=None)
                    del observed[second["request_id"]]
                else:
                    # The second offer occurs before the first response finishes.
                    second["offered_ns"] = first["finished_ns"] - 1
                report["summary"] = summarize_ledger(ledger)
                with self.assertRaisesRegex(ValueError, error):
                    compare(altered)

    def test_no_warmup_and_failed_warmup_still_allow_measured_pairs(self):
        for enabled in (False, True):
            with self.subTest(warmup_enabled=enabled):
                work = dict(workload(1), workers=2)
                if not enabled:
                    work["warmup"] = None
                reference = capture(work, (30,))
                candidate = capture(work, (40,), "d")
                if enabled:
                    report = candidate["capture"]
                    terminal = report["observations"]["#warmup/0"]["response"]
                    terminal.pop("data")
                    terminal.update(outcome="error", error={"code": "output_limit", "message": "authored error"})
                    report["ledger"]["requests"][0]["outcome"] = "error"
                    report["summary"] = summarize_ledger(report["ledger"])
                result = compare_stream_captures(work, reference, candidate, expected_tokenizer_sha256=TOKENIZER)
                self.assertEqual(result["candidate"]["counts"]["warmup"], 2 if enabled else 0)
                self.assertEqual(result["coverage"]["matched"], 1)

    def test_cli_repeats_the_native_comparison_and_rejects_a_different_pin(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            paths = [parent / f"{name}.json" for name in ("work", "reference", "candidate")]
            for path, value in zip(paths, (self.work, self.left, self.right)):
                path.write_bytes(raw(value))
            command = [sys.executable, "-B", "-m", "inference_benchmarks.matched", "compare",
                       *map(str, paths), "--tokenizer-sha256"]
            result = subprocess.run([*command, TOKENIZER], capture_output=True, timeout=25)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, raw(self.compare()))
            invalid = subprocess.run([*command, "0" * 64], capture_output=True, timeout=25)
            self.assertEqual((invalid.returncode, invalid.stdout), (1, b""))
