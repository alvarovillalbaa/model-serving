# Local JSONL serving v1

Last updated: 2026-11-25

The standard-library worker uses Model Architectures for portable weight
loading and greedy generation, Model Tokenizers for byte-BPE artifacts, and
Model Data for chat rendering. These three modules must be available when
the caller selects `--backend cpu-reference` or `--backend cpu-kv`. Their
source bytes and the serving package bytes contribute to the backend digest.
The latter mode requires the architecture's incremental iterator and also
binds the mode to the backend digest. The choice is made at worker launch.

## Launch and lifecycle

Use the [launch command](../../README.md#start-here) with hash-pinned
`tiny-causal-weights/v1` and `byte-bpe/v1` artifacts. The model and tokenizer
must agree on full tokenizer identity and vocabulary size. The worker
supports hidden dimensions up to eight and uses at most 32 context tokens.

Each path must resolve to a regular file. The launcher checks the opened
file descriptor and reads at most one byte beyond the 1 MiB model or
16 KiB tokenizer limit. On POSIX it opens the path without waiting for a
named-pipe writer. Symlinks that resolve to regular artifacts are accepted.
The buffered, streamed, and batch launchers share this reader.
[Worked loading example](../references/theory.md#open-and-verify-the-artifact-before-readiness)

Launch emits a `model-serving.jsonl-ready/v1` frame with a unique
`server_id`. `target_id` binds the weight, tokenizer, backend, profile
and limits. Independent workers with the same configuration share a target
ID and have separate instance IDs.

Commands and responses are UTF-8 JSON with a terminating newline and a
limit of 8,192 bytes per frame. Send these lines individually:

```jsonl
{"id":"ready-check","operation":"status"}
{"id":"example","operation":"chat","request":{"messages":[{"role":"user","content":"r?"}],"max_tokens":2,"temperature":0,"stream":false}}
{"id":"done","operation":"stop"}
```

Each `model-serving.jsonl-response/v1` frame carries the request ID,
server ID and outcome. A stop responds with status `stopped` and exits.
An EOF between frames also exits. The request budget defaults to 32
admitted chat attempts and can be set to 1–128. Each worker handles one
command at a time. Commands that fail chat validation count toward its limit.
Status and stop remain available at the request limit.

## Chat response

Chat accepts 1–8 messages with explicit system, user or assistant roles
and text content. The last message must be a user message. Optional
`model` must match the loaded weight digest. `max_tokens` must be 1–8,
including the context check. Only greedy and nonstreaming generation
are supported. The renderer adds BOS and the final assistant marker.

A successful response has a chat-completion-shaped `data` object containing
one assistant choice, raw generated token IDs, prompt and completion counts,
and worker execution time in nanoseconds. `data.model` repeats the loaded
weight digest from readiness, including when the request omitted `model`.
An EOS token counts toward usage
and is omitted from visible text. A nonstreaming response has no separate
first-token observation. Unsupported requests and invalid generated text
return typed errors. Invalid artifact pins reject the launch before readiness.
Malformed or oversized command frames end the worker with an error.
The local benchmark checks that the length of the explicit ID list matches
the reported completion count before it counts the reply as a success.
[Benchmark attribution and accounting](../../packages/inference-benchmarks/docs/specs/jsonl-capture-v1.md#observations)

The serial and batch workers share
`model_serving.worker.pack_chat_prompt`. Offline readers can use this
function with the pinned encoder, Model Data packing module and loaded
vocabulary to reconstruct the exact prompt prefix. Supply the ready
frame's context size and the workload's model digest. The function
validates the request, then returns the rendered token prefix and the
requested output budget without loading weights or starting a worker.
[Prompt rendering worked example](../references/theory.md#count-tokens-at-the-worker-boundary)

The transport is local pipes. [Streaming over those pipes](stream-jsonl-v2.md)
uses a separate entry point. HTTP compatibility and
in-process request cancellation have separate acceptance requirements.
An owning client can terminate the worker process on a transaction deadline.
