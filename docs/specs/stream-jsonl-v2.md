# Local JSONL token streaming v2

Launch the streaming worker with the same explicit artifact pins as the
[buffered worker](local-jsonl-v1.md).

```sh
python3 -B -m model_serving.streaming --backend cpu-reference \
  --model MODEL.json --model-sha256 MODEL_DIGEST \
  --tokenizer TOKENIZER.json --tokenizer-sha256 TOKENIZER_DIGEST
```

The first line uses the v1 ready envelope with an explicit
`stream_protocol: "model-serving.jsonl-stream/v2"`, `eos_token_id` and the
streaming profile. Those capabilities participate in the target digest. Status,
stop and requests with `stream: false` use the v1 command and reply format.
Clients issue one command at a time and drain its reply before sending another.
The existing backend digest includes package source files, so adding the
streaming module changes the backend digest reported by the buffered worker too.

To reproduce the target digest, hash the UTF-8 JSON object containing
`profile`, `model_sha256`, `tokenizer_sha256`, `backend_sha256`,
`context_tokens`, `max_output_tokens`, `max_requests`,
`stream_protocol`, and `eos_token_id`. Use sorted keys, compact separators,
and a final newline. The last two fields are specific to streaming.
The server ID and current request count belong to the worker instance.
[Benchmark validation](../../packages/inference-benchmarks/docs/references/theory.md#check-what-the-target-digest-identifies)

Send a normal chat command with `stream: true` to receive zero or more token
events followed by one terminal event. All stream events carry `schema`, the
command `id`, the ready receipt's `server_id` and an `event` discriminator.
The same limits on requests, context, output tokens, and JSONL frame size apply.
The worker admits a request only when the rendered prompt plus its
requested `max_tokens` fit the advertised `context_tokens`. For example,
a request with a 21-token prompt and a four-token budget needs 25
positions. A 24-token worker returns an `invalid_request` terminal
before generating any tokens, even if the model could emit EOS sooner.
[Client-side validation and accounting](../../packages/inference-benchmarks/docs/references/theory.md#reserve-the-requested-output-before-counting-success)

| Event | Additional fields | Meaning |
| --- | --- | --- |
| `token` | `index`, `token_id`, `text_delta`, `eos` | Zero-based generated position, integer token ID, newly completed UTF-8 text, EOS flag |
| `terminal` | `outcome: "success"`, `emitted_tokens`, `data` | Complete chat result, including output IDs, joined visible text, finish reason, usage and worker durations |
| `terminal` | `outcome: "error"`, `emitted_tokens`, `error` | Error code and message with the count of prior token events |

The `cpu-reference` backend evaluates the causal prefix for each next token.
`cpu-kv` computes each position once within the request. Both backends flush
each token event before advancing. The worker records `first_token_elapsed_ns` from
the start of generation to the first event being ready to write.
`stream_elapsed_ns` measures through preparation of the terminal result,
including prior writes and any pipe backpressure. A separate client can time
when it reads each frame.

The worker can finish generation successfully even when the client has
exhausted its own transaction budget. A benchmark may retain the token
events it decoded in time and classify the request as a timeout. Its
deadline comes from the client clock. [Client deadline example](../../packages/inference-benchmarks/docs/references/theory.md#a-deadline-applies-to-the-decoded-observation)

For the byte-only tokenizer, a generated sequence of `195, 169, 259` has
text deltas of `""`, `"é"`, and `""` when 259 is EOS. Completion usage is
three tokens and the visible result is `é`. The tokenizer owns incremental
UTF-8 decoding. If the output budget ends after 195, the worker emits one
token event and then a `model_output_error` terminal with
`emitted_tokens: 1`. Invalid chat input produces `invalid_request` before
generation. A stopped worker or exhausted request quota produces `unavailable`
at the same stage. Both report zero emitted tokens. A process or pipe failure
can interrupt the stream before a terminal event.

Each new worker starts with zero attempts. Every admitted chat uses one
`max_requests` slot before request validation, including a warm-up sent as
a chat and an input that later returns `invalid_request`. Once the quota is
exhausted, further chats return `unavailable` without advancing `attempted`.
`status` and `stop` remain available and report the same attempt count.
[Worked benchmark replay](../../packages/inference-benchmarks/docs/references/theory.md#warm-up-can-exhaust-a-request-quota)

This contract is for local subprocess pipes. HTTP and hosted adapters remain
separate transport work.
