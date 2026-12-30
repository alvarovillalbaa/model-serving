# Matched stream comparison v1

Use this profile when two executions should receive the same v2 streaming
workload and produce identical output. It supports comparisons between
backends and repeated runs against the same target.

```sh
PYTHONPATH=src python3 -B -m inference_benchmarks.matched capture \
  workload.json -- WORKER REFERENCE_ARGS > reference.json
PYTHONPATH=src python3 -B -m inference_benchmarks.matched capture \
  workload.json -- WORKER CANDIDATE_ARGS > candidate.json
PYTHONPATH=src python3 -B -m inference_benchmarks.matched compare \
  workload.json reference.json candidate.json --tokenizer-sha256 TOKENIZER_DIGEST
```

The Python equivalents are `capture_pinned_stream(workload, argv)` and
`compare_stream_captures(workload, reference, candidate,
expected_tokenizer_sha256=...)`. The capture envelope keeps the ordinary
[v2 capture](jsonl-stream-v2.md) and adds its canonical workload SHA-256.
The hash covers the workload's fields, payloads, arrival offsets, read
deadline and warm-up after sorting JSON object keys and adding one LF.
The capture takes a single copy of that decoded workload before running it.

New acquisitions use `inference-benchmarks.pinned-stream-capture/v2`.
In that envelope, the client starts the deadline at the ledger's
`started_ns`. Replay requires every retained token and terminal
timestamp to be strictly before `started_ns + timeout_ms × 1,000,000`,
including warm-ups, application errors and incomplete streams. This
check uses the frame timestamp. The ledger's `finished_ns` also includes
post-decode validation. A transport timeout must finish at or after the
deadline. Any retained token prefix must still have been decoded before it.
The v1 envelope remains readable with its
original interval checks because its client sampled the deadline origin
separately and that sample was never retained. The comparison report
keeps its existing schema and hashes the supplied capture envelopes.
[Worked timing example](../references/theory.md#reconstruct-the-deadline-from-the-captured-start)

Both captures must bind the supplied workload hash. Their workers must
declare the requested model digest and the independently supplied tokenizer
digest, with matching EOS ID, context and output cap. The report binds both
capture envelopes and includes their target and backend identities.
For `portable-cpu-jsonl-stream/v2`, replay verifies the target digest
against the same ready fields as live capture before checking the token
events. Ready declarations come from the selected target. Use trusted captures.
[Target digest and worked example](../references/theory.md#check-what-the-target-digest-identifies)

Offline comparison rebuilds the ledger summary, checks the request and
warm-up inventory, checks the offered groups and worker intervals, and walks
the retained token events and terminal messages. It checks response identity,
event order, token counts, timing bounds and teardown receipts. Successful
terminals must satisfy the same advertised output cap and context reservation
as live capture, using the requested maximum even when EOS arrives early.
Every retained chat token and terminal frame must fit in 8,192 bytes
including the newline when encoded as compact UTF-8 JSON. The terminal
has its own byte bound even when every token event fits separately.
[Worked byte-count example](../references/theory.md#check-the-byte-bound-after-decoding)

### Replay text against the tokenizer

Python callers can pass `new_text_decoder` to `compare_stream_captures`.
Load the tokenizer artifact against the same independent digest supplied
as `expected_tokenizer_sha256`, then supply a zero-argument factory for
that tokenizer. The factory returns a fresh session with `feed(token_id)`
and `finish()` methods. Both return the newly completed text as a string.
The benchmark library accepts the caller's adapter and remains independent
of tokenizer packages.

Replay checks each delta in order, including retained prefixes and warm-up.
It feeds ordinary tokens and calls `finish()` at EOS. Success at the
requested length also requires `finish()` to complete with empty text.
A prefix ending in an application error or transport loss may retain an
unfinished character when EOS did not arrive. Measurements and report
fields come from the original capture. [Worked UTF-8 example](../references/theory.md#verify-when-token-bytes-become-text)

### Check scheduling and lifecycle

For each shared workload offset, dispatched requests form a prefix in
workload order. Their worker identities must occur once each in increasing
readiness-roster order. Any remaining requests in that group are recorded as
`not_dispatched`. Worker availability can vary between groups, so a group can
use any ordered subset of the roster. Replay recovers request order from the
workload and accepts any ordering of the saved ledger rows.
[Worked simultaneous dispatch example](../references/theory.md#one-dispatch-per-worker-in-a-simultaneous-group)

Across groups, any worker that serves a request must have finished its
previous request by the new group's recorded `offered_ns`. The capture takes
its availability snapshot before recording the offer and may start the
request thread later. The `finished_ns <= offered_ns` check applies to both
capture envelope versions. Tied clock readings are allowed. These readings
give a necessary condition for admission, since worker readiness was
sampled before the offer.
[Worked timing example](../references/theory.md#an-open-loop-offer-cannot-wait-for-a-worker)

A transport error retires that worker instance. Any later dispatch to the
same instance or any stop response from it invalidates the capture. Other
workers can continue serving. A validated terminal with outcome `error`
leaves its worker eligible for later requests. Saved error terminals are
checked against the same request and token prefix rules as live capture.
[Worked worker lifecycle](../references/theory.md#transport-failure-retires-a-worker)

When the workload declares a warm-up, `#warmup/i` must record a dispatch to
the worker at index `i` in the readiness roster. Each offer must follow the
previous warm-up's completion, and all warm-up attempts must finish before
measurement begins. Application and transport failures remain observable
warm-up attempts. A workload with `warmup: null` requires no warm-up rows.
[Worked worker-assignment example](../references/theory.md#warm-up-belongs-to-a-worker-instance)

For `portable-cpu-jsonl-stream/v2`, replay also checks each worker's advertised
`max_requests` in dispatch order. Warm-up and measured dispatches share that
worker's quota. A terminal before exhaustion must consume a slot, including
`invalid_request`. Once the slots are used, the only valid terminal is
`unavailable` with zero emitted tokens. A transport failure without a decoded
frame can still occur at that boundary. A retained token proves the worker
started to generate and requires an available slot. This check applies to
both capture envelopes. Other stream profiles keep their own request policies.
[Worked request-quota example](../references/theory.md#warm-up-can-exhaust-a-request-quota)

| Pair status | Meaning |
| --- | --- |
| `matched` | Both succeeded with equal token IDs, text deltas, EOS status and prompt/output usage |
| `different_output` | Both succeeded and their corresponding streams differ |
| `non_success` | At least one attempt timed out, errored or did not dispatch |

Every measured request contributes one pair status. Each arm also keeps its
ledger outcome counts, partial-token count, unknown-count coverage and clean
shutdown count. Warm-up is verified but kept outside paired samples.

Each matched pair contributes client completion time through terminal
validation and dispatch-to-first-token time. Outputs with two or more tokens also
contribute first-to-last token time, including EOS if emitted. The third
interval spans decoding and client transport after the first token.
It excludes final terminal validation. The report returns paired per-request
intervals and nearest-rank p50 and p95 for reference, candidate, and signed
`candidate - reference` deltas on the same matched subsets. Empty samples
carry null quantiles. [Worked pairing arithmetic](../references/theory.md#pair-the-same-request-before-reducing)

This is a descriptive local transport profile. It leaves inferential tests,
GPU memory, provider billing and cross-host effects outside the comparison.
