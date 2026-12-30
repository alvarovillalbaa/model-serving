# Decoding, cache memory, and serving behavior

Last updated: 2026-11-21

The [local JSONL worker](../specs/local-jsonl-v1.md) serves portable weights
with greedy decoding. The `cpu-reference` backend recomputes the token prefix.
The optional `cpu-kv` backend holds per-layer positions in memory for one request.

## From weights to a sequence

An autoregressive model supplies a distribution for the next token conditioned
on the prompt and generated prefix. For output tokens `y_1 ... y_k` and prompt
`x`, the sequence probability factors as:

```text
P(y_1, ..., y_k | x) = product_t P(y_t | x, y_1, ..., y_(t-1))
```

The runtime repeatedly computes logits, applies the declared decoding rule,
and appends a token until a stop condition. Greedy decoding chooses a maximum;
sampling draws from a declared distribution and random state. Model weights
alone do not identify behavior: tokenizer, chat template, precision, runtime,
sampling parameters, and stopping rules matter too. Transformer attention is
introduced in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Why cache identity matters

A KV cache retains previous attention keys/values so a decoder can reuse them
for later tokens. It depends on model, prefix, position, and compatible runtime
state. Reusing a cache for a different prompt or model can silently change the
answer. Cache-enabled and full-prefix computation should agree within a declared
numeric tolerance on a tiny deterministic example. The worker binds the
backend selection to its target identity and creates fresh decoder state for
every chat. A stream flushes each token before asking the decoder for the next.

For a conventional dense per-layer cache, an illustrative byte accounting is:

```text
cache bytes = 2 * layers * batch * cached_tokens * kv_heads * head_dimension * bytes_per_element
```

The factor two counts keys and values. For two layers, batch one, four tokens,
two KV heads, head dimension eight, and four bytes/element, this is 1024 bytes.
This derivation excludes weights, activations, allocator overhead, fragmentation,
and other buffers; it is not a memory measurement or admission guarantee. An
adapter must declare its actual cache format and observation coverage.

## Count tokens at the worker boundary

For byte-only tokenization, the text `é?` contributes three byte tokens.
The chat rendering adds BOS, a user marker, an end marker and an assistant
marker, so the prompt has seven tokens. If a fixed head prefers the ASCII
byte for `A`, two greedy steps return `AA` with two completion tokens.
If the head instead prefers EOS, the model emits one token and the visible
message is empty. The tests construct those heads from valid portable weights.

Worker execution time starts at generation and ends after decoding the
output. A client measures its own dispatch-to-response interval, which can
include serialization and process scheduling. A nonstreaming response arrives
as one frame, so its separate first-token time is unavailable.

A replay reader can pack the original request with the same chat
formatter and a separately pinned tokenizer. The generation prefix
ends at the assistant marker. The empty assistant
message's end marker and padding never reach the model. Packed length
can therefore be verified from the original request and ready context
even after the model file has been removed.
[Prompt replay API](../specs/local-jsonl-v1.md#chat-response) · [Buffered observation checks](../../packages/inference-benchmarks/docs/specs/matched-batch-v1.md#replay-the-completion-content)

## Check the math through each worker

Portable weights can exercise a numerical edge case through the same
JSONL launchers used for ordinary requests. In Lab's projection fixture,
only the byte for `A` leaves a value of 1 after the large terms cancel.
The prompt `A` has five packed positions, so the final prompt row receives
a mean value of `1/5`. For `B` the mean is zero. A fixed competing logit
at `0.1` lies between the two resulting logits and picks different
tokens for the two prompts. Lab checks both buffered backends, both
streamed backends and the shared-prefix batch worker against these
expected tokens, including event ordering and token accounting.
[Worked projection](https://github.com/alvarovillalbaa/model-pretraining/blob/main/packages/model-architectures/docs/references/theory.md#keep-finite-matrix-entries-after-cancellation) · Lab verification (local Lab record `docs/results/2026/11-21/finite-value-projection.md`)

## Open and verify the artifact before readiness

The byte cap limits how much data the launcher can read after it has an
open descriptor. A named pipe presents a different problem. Opening its
read end in blocking mode can wait for a writer before any bytes are
available. The launcher opens with the POSIX nonblocking flag and checks
the descriptor's type before reading. Checking the open descriptor ties
the type check to the object actually read. Once it has a regular file,
the launcher reads a bounded snapshot and the component loaders check
the weight and tokenizer digests.

For example, Lab packs a model and its tokenizer into a Research Artifacts
bundle, removes the producer files, and restores the bundle into a fresh
cache. The same model emits `AB` followed by EOS in buffered, streamed,
and batch workers. The bundle also contains a second tokenizer with the
same vocabulary projection and a different training corpus identity.
That tokenizer has valid cached bytes under its own digest. The model
loader checks its full identity and the worker rejects it before readiness.
Cross-repository verification (local Lab record `docs/results/2026/11-21/serving-artifact-launch.md`)

## First implementation checks

| Behavior | Bounded acceptance example |
| --- | --- |
| Artifact compatibility | Tiny external weights/config/tokenizer load; a mismatched vocabulary or shape rejects before serving |
| Decoding and stopping | Known-answer weights distinguish EOS, length cap, and unsupported requests |
| Cache correctness | Model Architectures checks full logit equality. Worker tests check flush order and a fresh prefix on the next request. |
| Lifecycle | Ready, status, request and stop bind to one instance. The client observes worker exit. |
| Errors and telemetry | Unsupported capabilities and invalid inputs are explicit; absence of a server-side measurement is never zero |

Model-architectures owns model math and weight compatibility; the serving
adapter must check what its actual runtime supports. Inference-benchmarks owns
load generation and aggregate latency/throughput methodology. Open Evals or
another evaluator owns quality scores. The local worked comparison holds
weights, prompts, and decoding parameters fixed and checks both logits and
stream behavior. Lab KV study (local Lab record `docs/results/2026/11-19/kv-decoding.md`)

The matched latency study (local Lab record `docs/results/2026/11-19/kv-stream-latency.md`)
compares both backends at several prompt and output lengths. The first-token
boundary includes the prompt pass. The first-to-last token boundary measures
the remaining decode and client transport when the response has multiple
tokens.
