"""A single resident CPU model with bounded, explicit request and stop operations."""

from hashlib import sha256
from importlib.resources import files
import json
from time import perf_counter_ns
from uuid import uuid4

MAX_FRAME_BYTES = 8192
READY = "model-serving.jsonl-ready/v1"
RESPONSE = "model-serving.jsonl-response/v1"


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read_json(raw):
    def unique(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError("duplicate JSON field")
            record[key] = value
        return record

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, RecursionError) as error:
        raise ValueError("expected bounded UTF-8 JSON") from error


def backend_digest(*modules):
    source = {module.__name__: {path.name: sha256(path.read_bytes()).hexdigest()
                               for path in files(module).iterdir() if path.is_file() and path.name.endswith(".py")}
              for module in modules}
    source[__package__] = {path.name: sha256(path.read_bytes()).hexdigest()
                           for path in files(__package__).iterdir() if path.is_file() and path.name.endswith(".py")}
    return sha256(json_bytes(source)).hexdigest()


def validate_command(command):
    if (type(command) is not dict or set(command) not in ({"id", "operation"}, {"id", "operation", "request"})
            or type(command["id"]) is not str or not command["id"].strip()
            or len(command["id"].encode()) > 128):
        raise ValueError("invalid JSONL command envelope")


def pack_chat_prompt(request, *, model_sha256, context_tokens, encoder, packing, vocabulary):
    """Return the generation prefix and output budget without loading model weights."""
    if type(request) is not dict or not {"messages", "max_tokens"} <= request.keys() <= {
            "model", "messages", "max_tokens", "temperature", "stream"}:
        raise ValueError("unsupported chat request fields")
    if request.get("model", model_sha256) != model_sha256:
        raise ValueError("request model does not match loaded weights")
    temperature = request.get("temperature", 0)
    if request.get("stream", False) is not False or type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("the local worker supports nonstreaming greedy decoding")
    maximum, messages = request["max_tokens"], request["messages"]
    if type(maximum) is not int or not 1 <= maximum <= 8:
        raise ValueError("max_tokens must be an integer from 1 to 8")
    if type(messages) is not list or not 1 <= len(messages) <= 8:
        raise ValueError("expected 1 to 8 chat messages")
    native = []
    for message in messages:
        if (type(message) is not dict or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or type(message["content"]) is not str):
            raise ValueError("messages require an explicit role and text content")
        native.append(packing.ChatMessage(message["role"], encoder.encode(message["content"])))
    if native[-1].role != "user":
        raise ValueError("generation requires a final user message")
    native.append(packing.ChatMessage("assistant", ()))
    example = packing.ChatExample("request", tuple(native))
    policy = packing.PackingPolicy(context_tokens, context_tokens, include_bos=True)
    layout = packing.pack_examples([example], vocabulary=vocabulary.vocabulary, policy=policy, artifact=vocabulary)
    if layout.examples[0].truncated:
        raise ValueError("request exceeds model context")
    length = layout.examples[0].retained_length
    # Remove the empty assistant message's END delimiter and any padding.
    prompt = layout.blocks[0].token_ids[:length - 1]
    if len(prompt) + maximum > context_tokens:
        raise ValueError("prompt plus requested output exceeds model context")
    return prompt, maximum


class LocalWorker:
    def __init__(self, model, model_sha256, tokenizer, tokenizer_sha256, *, architecture, tokenizers, packing,
                 max_requests=32, backend="cpu-reference"):
        if type(max_requests) is not int or not 1 <= max_requests <= 128:
            raise ValueError("max_requests must be an integer from 1 to 128")
        if backend not in ("cpu-reference", "cpu-kv"):
            raise ValueError("unsupported CPU backend")
        self._incremental = None
        if backend == "cpu-kv":
            self._incremental = getattr(architecture, "iter_generate", None)
            if not callable(self._incremental):
                raise ValueError("cpu-kv requires an architecture with incremental generation")
        self.encoder = tokenizers.load_artifact(tokenizer, expected_sha256=tokenizer_sha256)
        info = self.encoder.inspect()
        reference = {"revision": info["revision"], "sha256": info["artifact_sha256"]}
        self.params = architecture.load_model(model, expected_sha256=model_sha256, expected_tokenizer=reference).parameters
        self.vocabulary = packing.load_tokenizer_artifact(self.encoder.vocabulary_bytes(),
            expected_sha256=info["vocabulary_sha256"], revision=info["revision"])
        if self.params.vocab_size != self.vocabulary.vocabulary.vocab_size or self.params.dimension > 8:
            raise ValueError("model vocabulary or hidden dimension is incompatible")
        self.architecture, self.packing = architecture, packing
        self.limit = max_requests
        self.context = min(32, self.params.max_positions)
        self.server_id = uuid4().hex
        self.state = "ready"
        self.attempted = 0
        source_digest = backend_digest(architecture, tokenizers, packing)
        if self._incremental is not None:
            source_digest = sha256(json_bytes({"source_sha256": source_digest, "backend": backend})).hexdigest()
        identity = {"model_sha256": model_sha256, "tokenizer_sha256": tokenizer_sha256,
                    "backend_sha256": source_digest,
                    "context_tokens": self.context, "max_output_tokens": 8, "max_requests": self.limit,
                    "profile": "portable-cpu-jsonl/v1"}
        self.identity = {**identity, "target_id": sha256(json_bytes(identity)).hexdigest()}

    def status(self):
        return {"status": self.state, "attempted": self.attempted, "max_requests": self.limit}

    def ready(self):
        return {"schema": READY, "server_id": self.server_id, **self.identity, **self.status()}

    def _tokens(self, prompt, maximum, eos, *, streaming=False):
        if self._incremental is not None:
            yield from self._incremental(prompt, self.params, max_new_tokens=maximum, eos_id=eos)
        elif streaming:
            prefix = tuple(prompt)
            for _ in range(maximum):
                (token,) = self.architecture.generate(prefix, self.params, max_new_tokens=1, eos_id=eos)
                yield token
                if token == eos:
                    return
                prefix += (token,)
        else:
            yield from self.architecture.generate(prompt, self.params, max_new_tokens=maximum, eos_id=eos)

    def _chat(self, request):
        return pack_chat_prompt(request, model_sha256=self.identity["model_sha256"], context_tokens=self.context,
                                encoder=self.encoder, packing=self.packing, vocabulary=self.vocabulary)

    def _completion(self, prompt, output):
        stopped = bool(output and output[-1] == self.vocabulary.vocabulary.end_id)
        text = self.encoder.decode(output[:-1] if stopped else output)
        return {"object": "chat.completion", "model": self.identity["model_sha256"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop" if stopped else "length"}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(output),
                          "total_tokens": len(prompt) + len(output)},
                "token_ids": list(output)}

    def handle(self, command):
        validate_command(command)
        request_id, operation = command["id"], command["operation"]
        envelope = {"schema": RESPONSE, "id": request_id, "server_id": self.server_id}

        def error(code, detail):
            return {**envelope, "outcome": "error", "error": {"code": code, "message": detail}}

        if operation in ("status", "stop") and "request" not in command:
            if operation == "stop":
                self.state = "stopped"
            return {**envelope, "outcome": "success", "data": self.status()}
        if operation != "chat" or "request" not in command:
            return error("unsupported_operation", "expected a status, chat or stop operation")
        if self.state != "ready" or self.attempted == self.limit:
            return error("unavailable", "worker stopped or request budget exhausted")
        self.attempted += 1
        try:
            prompt, maximum = self._chat(command["request"])
        except ValueError as exc:
            return error("invalid_request", str(exc))
        eos = self.vocabulary.vocabulary.end_id
        started = perf_counter_ns()
        try:
            output = tuple(self._tokens(prompt, maximum, eos))
            data = self._completion(prompt, output)
        except ValueError:
            return error("model_output_error", "model generation did not produce decodable text")
        data["timing"] = {"execution_ns": perf_counter_ns() - started, "first_token_ns": None}
        frame = {**envelope, "outcome": "success", "data": data}
        if len(json_bytes(frame)) > MAX_FRAME_BYTES:
            return error("output_limit", "model response exceeds one JSONL frame")
        return frame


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
        emit(worker.handle(read_json(raw)))
