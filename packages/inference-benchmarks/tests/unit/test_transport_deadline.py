"""T2 verify deadline handling around a decoded frame with an authored client clock."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference_benchmarks import batched, capture as transport


class DecodedFrameDeadlineTests(unittest.TestCase):
    def test_ready_and_request_waits_use_their_respective_budgets(self):
        ready = {"schema": "model-serving.jsonl-ready/v1", "status": "ready",
                 "target_id": "a" * 64, "model_sha256": "b" * 64, "server_id": "fixture"}
        command = {"id": "request", "operation": "chat", "request": {}}
        response = {"schema": "model-serving.jsonl-response/v1", "id": "request",
                    "server_id": "fixture", "outcome": "success"}
        for startup_ms in (2, 30_000):
            with self.subTest(startup_ms=startup_ms), patch.object(
                transport.subprocess, "Popen"
            ), patch.object(transport.os, "set_blocking"), patch.object(
                transport, "perf_counter_ns", side_effect=(100, 200)
            ), patch.object(
                transport._Worker, "_receive", side_effect=((ready, 101), (response, 201))
            ) as receive, patch.object(transport._Worker, "_send") as send:
                worker = transport._Worker(["fixture"], 2, startup_timeout_ms=startup_ms)
                self.assertEqual(worker.exchange(command), response)
                self.assertEqual([call.args[0] for call in receive.call_args_list],
                                 [100 + startup_ms * 1_000_000, 2_000_200])
                send.assert_called_once_with(command, 2_000_200)

    def test_readiness_timeout_is_identified_and_reaps_the_process(self):
        with patch.object(transport.subprocess, "Popen") as launch, patch.object(
            transport.os, "set_blocking"
        ), patch.object(transport._Worker, "_receive", side_effect=TimeoutError("wire timeout")):
            process = launch.return_value
            process.poll.return_value = None
            with self.assertRaisesRegex(TimeoutError, "worker readiness deadline expired"):
                transport._Worker(["fixture"], 2, startup_timeout_ms=15_000)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=0.3)
            process.stdin.close.assert_called_once()
            process.stdout.close.assert_called_once()

    def test_invalid_budgets_fail_before_launch_in_every_mode(self):
        plan = {"schema": "inference-benchmarks.jsonl-workload/v1", "workload_id": "fixture", "workers": 1,
                "expected_model_sha256": "a" * 64, "timeout_ms": 10, "warmup": None,
                "requests": [{"request_id": "request", "offset_ns": 0,
                              "request": {"stream": True}}]}
        stream = {**plan, "schema": "inference-benchmarks.jsonl-stream-workload/v2"}
        group = {"schema": batched.WORKLOAD_SCHEMA, "workload_id": "fixture", "timeout_ms": 10, "warmup": None,
                 "model_sha256": "a" * 64, "tokenizer_sha256": "b" * 64, "eos_token_id": 259,
                 "groups": [{"id": "g", "requests": [{"max_tokens": 1}]}]}
        invalid_startup = [("startup_timeout_ms", value) for value in (None, True, 0, 30_001, 10.0, "10")]
        for field, invalid in [*invalid_startup, ("timeout_ms", 5001)]:
            for workload in (plan, stream, group):
                with self.subTest(field=field, invalid=invalid, schema=workload["schema"]), patch.object(
                    transport.subprocess, "Popen"
                ) as launch:
                    changed = {**workload, "startup_timeout_ms": 15_000, field: invalid}
                    with self.assertRaisesRegex(ValueError, rf"^{field} must be an integer"):
                        if workload is group:
                            batched.capture_groups(changed, ["fixture"], mode="batch")
                        else:
                            transport.capture(changed, ["fixture"])
                    launch.assert_not_called()

    def test_early_empty_wait_rechecks_the_clock_before_timing_out(self):
        for reading, ready in ((True, ([7], [], [])), (False, ([], [7], []))):
            with (self.subTest(reading=reading),
                  patch.object(transport, "perf_counter_ns", side_effect=(100, 150)),
                  patch.object(transport.select, "select", side_effect=(([], [], []), ready)) as wait):
                transport._wait_for(7, 200, reading=reading)
                self.assertEqual([call.args[-1] for call in wait.call_args_list], [100 / 1e9, 50 / 1e9])
        with patch.object(transport, "perf_counter_ns", side_effect=(100, 200)), patch.object(
            transport.select, "select", return_value=([], [], [])
        ) as wait:
            with self.assertRaises(TimeoutError):
                transport._wait_for(7, 200, reading=True)
            wait.assert_called_once()

    def test_stream_timeout_starts_at_the_saved_client_start_time(self):
        worker = SimpleNamespace(ready={"server_id": "fixture"}, timeout_ms=2)
        row = transport._initial_row("sample", "measurement", 99)
        with patch.object(transport, "perf_counter_ns", side_effect=(100, 120, 130)), patch.object(
            transport.stream_events, "observe"
        ) as observe:
            transport._observe(worker, row, {"stream": True}, True)
        self.assertEqual(row["started_ns"], 100)
        self.assertEqual(observe.call_args.args[-1], 2_000_100)

    def test_complete_response_must_be_decoded_strictly_before_the_deadline(self):
        frame = {"schema": "model-serving.jsonl-response/v1", "id": "sample",
                 "server_id": "fixture", "outcome": "success"}
        command = {"id": "sample", "operation": "chat", "request": {}}
        deadline = 100

        for decoded_at in (deadline - 1, deadline, deadline + 1):
            with self.subTest(decoded_at=decoded_at):
                worker = transport._Worker.__new__(transport._Worker)
                worker.process = SimpleNamespace(stdout=Mock())
                worker.timeout_ms = 1
                worker.ready = {"server_id": "fixture"}
                worker.pending = bytearray(transport._json(frame))
                with patch.object(worker, "_send") as send, patch.object(
                    transport, "_deadline", return_value=deadline
                ), patch.object(transport, "perf_counter_ns", return_value=decoded_at):
                    if decoded_at < deadline:
                        self.assertEqual(worker.exchange(command), frame)
                    else:
                        with self.assertRaises(TimeoutError):
                            worker.exchange(command)
                send.assert_called_once_with(command, deadline)

    def test_observed_exchange_uses_the_saved_start_for_a_buffered_reply(self):
        frame = {"schema": "model-serving.jsonl-batch-response/v1", "id": "group",
                 "server_id": "fixture", "outcome": "error"}
        command = {"id": "group", "operation": "chat_batch", "request": []}
        start, timeout_ms = 100, 2
        deadline = 2_000_100
        for decoded_at in (deadline - 1, deadline, deadline + 1):
            with self.subTest(decoded_at=decoded_at):
                worker = transport._Worker.__new__(transport._Worker)
                worker.process = SimpleNamespace(stdout=Mock())
                worker.timeout_ms = timeout_ms
                worker.ready = {"server_id": "fixture"}
                worker.pending = bytearray(transport._json(frame))
                with patch.object(worker, "_send") as send, patch.object(
                    transport, "perf_counter_ns", return_value=decoded_at
                ):
                    if decoded_at < deadline:
                        result = worker.exchange_observed(command, response_schema=frame["schema"], started_ns=start)
                        self.assertEqual(result, (frame, decoded_at))
                    else:
                        with self.assertRaises(TimeoutError):
                            worker.exchange_observed(command, response_schema=frame["schema"], started_ns=start)
                send.assert_called_once_with(command, deadline)
