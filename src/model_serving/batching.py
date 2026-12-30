"""Serve bounded, buffered chat batches with a command-local shared KV prefix."""

from hashlib import sha256
from time import perf_counter_ns

from .__main__ import main as launch
from .worker import MAX_FRAME_BYTES, LocalWorker, json_bytes, validate_command


BATCH_RESPONSE = "model-serving.jsonl-batch-response/v1"
MAX_BATCH_ITEMS = 4


class BatchWorker(LocalWorker):
    """Accept explicit batches while preserving single chat and lifecycle commands."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._generate_batch = getattr(self.architecture, "generate_batch", None)
        if self._incremental is None or not callable(self._generate_batch):
            raise ValueError("batch worker requires batched CPU KV generation")
        identity = {**self.identity, "profile": "portable-cpu-jsonl-batch/v1", "max_batch_items": MAX_BATCH_ITEMS}
        del identity["target_id"]
        self.identity = {**identity, "target_id": sha256(json_bytes(identity)).hexdigest()}

    def handle(self, command):
        if type(command) is not dict or command.get("operation") != "chat_batch":
            return super().handle(command)
        validate_command(command)
        envelope = {"schema": BATCH_RESPONSE, "id": command["id"], "server_id": self.server_id}

        def error(code, detail):
            return {**envelope, "outcome": "error", "error": {"code": code, "message": detail}}

        items = command.get("request")
        if type(items) is not list or not 1 <= len(items) <= MAX_BATCH_ITEMS:
            return error("invalid_request", "expected 1 to 4 batch items")
        if self.state != "ready" or self.attempted + len(items) > self.limit:
            return error("unavailable", "worker stopped or remaining request budget is too small")
        self.attempted += len(items)
        prepared = []
        for index, item in enumerate(items):
            try:
                prepared.append(self._chat(item))
            except ValueError as exc:
                return error("invalid_request", f"batch item {index}: {exc}")

        prompts, budgets = zip(*prepared)
        started = perf_counter_ns()
        try:
            outputs = self._generate_batch(prompts, self.params, max_new_tokens=budgets,
                                           eos_id=self.vocabulary.vocabulary.end_id)
            results = [self._completion(prompt, output) for prompt, output in zip(prompts, outputs, strict=True)]
        except ValueError:
            return error("model_output_error", "batch generation did not produce decodable text for every item")
        frame = {**envelope, "outcome": "success", "data": {
            "items": results, "timing": {"execution_ns": perf_counter_ns() - started, "first_token_ns": None}}}
        if len(json_bytes(frame)) > MAX_FRAME_BYTES:
            return error("output_limit", "batch response exceeds one JSONL frame")
        return frame


def main(argv=None):
    return launch(argv, worker_type=BatchWorker, backends=("cpu-kv",), description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
