"""Validate the local JSONL stream and record token arrival on the client clock."""

STREAM = "model-serving.jsonl-stream/v2"
_ENVELOPE = {"schema", "id", "server_id", "event"}
_PRE_GENERATION_ERRORS = {"invalid_request", "unavailable"}


def _count(value):
    return type(value) is int and 0 <= value < 2**63


def validate_ready(ready):
    if (ready.get("stream_protocol") != STREAM or not _count(ready.get("eos_token_id"))
            or not _count(ready.get("max_output_tokens")) or not 1 <= ready["max_output_tokens"] <= 8):
        raise ValueError("stream capability and bounded output limit are required")
    if "context_tokens" in ready and (not _count(ready["context_tokens"]) or not ready["context_tokens"]):
        raise ValueError("worker context must be a positive token count")


def _frame_identity(frame, request_id, server_id):
    if (type(frame) is not dict or frame.get("schema") != STREAM or frame.get("id") != request_id
            or frame.get("server_id") != server_id):
        raise ValueError("stream frame identity mismatch")


def _matches_completion_identity(data, request, ready):
    model = ready["model_sha256"]
    return (type(data) is dict and data.get("object") == "chat.completion"
            and data.get("model") == model and request.get("model", model) == model)


def _token(frame, count, ended, limit, eos_token_id):
    if (frame.get("event") != "token" or frame.keys() != _ENVELOPE | {"index", "token_id", "text_delta", "eos"}
            or not _count(frame["index"]) or frame["index"] != count or ended
            or count >= limit or not _count(frame["token_id"]) or type(frame["text_delta"]) is not str
            or type(frame["eos"]) is not bool or frame["eos"] != (frame["token_id"] == eos_token_id)
            or frame["eos"] and frame["text_delta"]):
        raise ValueError("invalid, excessive or out-of-order token event")
    frame["text_delta"].encode("utf-8")  # JSON escapes can otherwise admit lone surrogates.


def _terminal(frame, token_ids, text, ended, request, ready):
    outcome = frame.get("outcome")
    if (not _count(frame.get("emitted_tokens")) or frame["emitted_tokens"] != len(token_ids)
            or outcome not in ("success", "error")):
        raise ValueError("terminal emitted token count or outcome differs")
    fields = _ENVELOPE | {"outcome", "emitted_tokens"}
    requested = request.get("max_tokens")
    valid_request_limit = _count(requested) and 1 <= requested <= ready["max_output_tokens"]
    if outcome == "error":
        error = frame.get("error")
        if (frame.keys() != fields | {"error"} or type(error) is not dict or error.keys() != {"code", "message"}
                or any(type(error[key]) is not str or not error[key] for key in error)):
            raise ValueError("invalid stream terminal error")
        if token_ids and (error["code"] in _PRE_GENERATION_ERRORS or not valid_request_limit):
            raise ValueError("stream terminal error contradicts the request or observed token prefix")
        return
    if not valid_request_limit:
        raise ValueError("successful stream request exceeds the worker output limit or lacks a valid max_tokens")
    data = frame.get("data")
    if (frame.keys() != fields | {"data"} or not _matches_completion_identity(data, request, ready)
            or data.keys() != {"object", "model", "choices", "usage", "token_ids", "timing"}
            or not token_ids or len(token_ids) > requested
            or not ended and len(token_ids) != requested):
        raise ValueError("invalid successful stream terminal")
    expected = [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                 "finish_reason": "stop" if ended else "length"}]
    if (type(data["token_ids"]) is not list or any(not _count(token) for token in data["token_ids"])
            or data["token_ids"] != token_ids or data["choices"] != expected
            or type(data["choices"][0]["index"]) is not int):
        raise ValueError("terminal content differs from the observed stream")
    usage, timing = data["usage"], data["timing"]
    if (type(usage) is not dict or usage.keys() != {"prompt_tokens", "completion_tokens", "total_tokens"}
            or any(not _count(value) for value in usage.values()) or usage["completion_tokens"] != len(token_ids)
            or not usage["prompt_tokens"] or usage["total_tokens"] != usage["prompt_tokens"] + len(token_ids)):
        raise ValueError("terminal usage differs from the observed stream")
    context = ready.get("context_tokens")
    if context is not None and usage["prompt_tokens"] + requested > context:
        raise ValueError("prompt plus reserved output exceeds worker context")
    if (type(timing) is not dict or timing.keys() != {"first_token_elapsed_ns", "stream_elapsed_ns"}
            or any(not _count(value) for value in timing.values())
            or timing["first_token_elapsed_ns"] > timing["stream_elapsed_ns"]):
        raise ValueError("invalid worker stream durations")


def verify_text(events, *, success, new_decoder):
    """Re-decode a structurally validated token prefix with the caller's tokenizer."""
    if not events:
        return
    decoder = new_decoder()
    for entry in events:
        frame = entry["frame"]
        index = frame["index"]
        try:
            delta = decoder.finish() if frame["eos"] else decoder.feed(frame["token_id"])
        except ValueError as error:
            raise ValueError(f"pinned tokenizer could not decode token event {index}") from error
        if delta != frame["text_delta"]:
            raise ValueError(f"stream text delta differs from the pinned tokenizer at token event {index}")
    if success and not events[-1]["frame"]["eos"]:
        try:
            remaining = decoder.finish()
        except ValueError as error:
            raise ValueError("successful stream ended with incomplete tokenizer text") from error
        if remaining != "":
            raise ValueError("successful stream omitted tokenizer text at completion")


def observe(worker, command, row, observation, deadline):
    """Preserve the validated token prefix even when the enclosing transaction fails."""
    events, token_ids, text = [], [], []
    observation.update(token_events=events, first_text_ns=None)
    ended = False
    ready = worker.ready
    max_tokens = ready["max_output_tokens"]
    requested = command["request"].get("max_tokens")
    if type(requested) is int and 1 <= requested <= max_tokens:
        max_tokens = requested
    worker._send(command, deadline)
    while True:
        frame, received = worker._receive(deadline)
        _frame_identity(frame, command["id"], ready["server_id"])
        if frame.get("event") == "terminal":
            _terminal(frame, token_ids, text, ended, command["request"], ready)
            row.update(outcome=frame["outcome"], output_tokens=len(token_ids))
            observation.update(response=frame, terminal_received_ns=received)
            return
        _token(frame, len(token_ids), ended, max_tokens, ready["eos_token_id"])
        ended = frame["eos"]
        token_ids.append(frame["token_id"])
        text.append(frame["text_delta"])
        events.append({"received_ns": received, "frame": frame})
        row["output_tokens"] = len(token_ids)
        if len(token_ids) == 1:
            row["first_token_ns"] = received
        if frame["text_delta"] and observation["first_text_ns"] is None:
            observation["first_text_ns"] = received
