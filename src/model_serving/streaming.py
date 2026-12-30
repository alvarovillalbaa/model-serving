"""Explicit streaming extension for the bounded local JSONL worker."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns

from .__main__ import _read
from .worker import LocalWorker, MAX_FRAME_BYTES, json_bytes, read_json

STREAM_SCHEMA = "model-serving.jsonl-stream/v2"


class StreamingWorker(LocalWorker):
    def ready(self):
        ready = super().ready()
        identity = {key: value for key, value in self.identity.items() if key != "target_id"}
        identity.update(profile="portable-cpu-jsonl-stream/v2", stream_protocol=STREAM_SCHEMA,
                        eos_token_id=self.vocabulary.vocabulary.end_id)
        return {**ready, **identity, "target_id": sha256(json_bytes(identity)).hexdigest()}

    def frames(self, command):
        request = command.get("request") if type(command) is dict else None
        if type(request) is not dict or request.get("stream") is not True or command.get("operation") != "chat":
            yield self.handle(command)
            return
        if (set(command) != {"id", "operation", "request"} or type(command["id"]) is not str
                or not command["id"].strip() or len(command["id"].encode("utf-8")) > 128):
            raise ValueError("invalid JSONL command envelope")
        envelope = {"schema": STREAM_SCHEMA, "id": command["id"], "server_id": self.server_id}
        output, deltas = [], []

        def failed(code, message):
            return {**envelope, "event": "terminal", "outcome": "error", "emitted_tokens": len(output),
                    "error": {"code": code, "message": message}}

        if self.state != "ready" or self.attempted == self.limit:
            yield failed("unavailable", "worker stopped or request budget exhausted")
            return
        self.attempted += 1
        try:
            prefix, maximum = self._chat({**request, "stream": False})
        except ValueError as error:
            yield failed("invalid_request", str(error))
            return

        from model_tokenizers.incremental import IncrementalText

        decoder = IncrementalText(self.encoder)
        eos = self.vocabulary.vocabulary.end_id
        started = perf_counter_ns()
        first = None
        stopped = False
        try:
            for index, token in enumerate(self._tokens(prefix, maximum, eos, streaming=True)):
                stopped = token == eos
                delta = decoder.finish() if stopped else decoder.feed(token)
                frame = {**envelope, "event": "token", "index": index, "token_id": token,
                         "text_delta": delta, "eos": stopped}
                if len(json_bytes(frame)) > MAX_FRAME_BYTES:
                    yield failed("output_limit", "token event exceeds one JSONL frame")
                    return
                if first is None:
                    first = perf_counter_ns() - started
                output.append(token)
                deltas.append(delta)
                yield frame
                if stopped:
                    break
            if not stopped:
                decoder.finish()
        except ValueError:
            yield failed("model_output_error", "model generation did not produce decodable text")
            return
        data = {"object": "chat.completion", "model": self.identity["model_sha256"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(deltas)},
                             "finish_reason": "stop" if stopped else "length"}],
                "usage": {"prompt_tokens": len(prefix), "completion_tokens": len(output),
                          "total_tokens": len(prefix) + len(output)},
                "token_ids": output,
                "timing": {"stream_elapsed_ns": perf_counter_ns() - started, "first_token_elapsed_ns": first}}
        terminal = {**envelope, "event": "terminal", "outcome": "success", "emitted_tokens": len(output),
                    "data": data}
        if len(json_bytes(terminal)) > MAX_FRAME_BYTES:
            yield failed("output_limit", "terminal response exceeds one JSONL frame")
        else:
            yield terminal


def serve(worker, source, destination):
    def emit(frame):
        destination.write(json_bytes(frame))
        destination.flush()

    emit(worker.ready())
    while worker.state == "ready":
        raw = source.readline(MAX_FRAME_BYTES + 1)
        if not raw:
            break
        if len(raw) > MAX_FRAME_BYTES or not raw.endswith(b"\n"):
            raise ValueError("JSONL command must be a complete line within 8192 bytes")
        for frame in worker.frames(read_json(raw)):
            emit(frame)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("cpu-reference", "cpu-kv"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--max-requests", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        import model_architectures as architecture
        import model_data as packing
        import model_tokenizers as tokenizers

        worker = StreamingWorker(_read(args.model, 1024 * 1024), args.model_sha256,
                                 _read(args.tokenizer, 16384), args.tokenizer_sha256,
                                 architecture=architecture, tokenizers=tokenizers, packing=packing,
                                 max_requests=args.max_requests, backend=args.backend)
        serve(worker, sys.stdin.buffer, sys.stdout.buffer)
    except (OSError, ValueError, ImportError) as error:
        print(f"model-serving-stream: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
