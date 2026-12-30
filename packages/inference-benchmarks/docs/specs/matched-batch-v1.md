# Matched buffered batch measurements

Last updated: 2026-11-25

Use `inference_benchmarks.batched` to present the same ordered set of
chat requests to one worker as individual transactions or one buffered
batch. The worker begins the next group after the preceding group ends.

```sh
python3 -B -m inference_benchmarks.batched capture serial WORKLOAD.json -- WORKER ARGS
python3 -B -m inference_benchmarks.batched capture batch WORKLOAD.json -- WORKER ARGS
python3 -B -m inference_benchmarks.batched compare WORKLOAD.json SERIAL.json BATCH.json
```

The `inference-benchmarks.jsonl-batch-workload/v1` object has `workload_id`,
`model_sha256`, `tokenizer_sha256`, `eos_token_id`, transaction `timeout_ms`
in 1–5,000, optional `startup_timeout_ms` in 1–30,000, a warm-up
request array (`null` to omit it), and an ordered `groups` array. Each
group has a distinct `id` and `requests`, an
ordered array of one to four buffered chat payloads. Up to 32 measured
groups and 128 total items are allowed. The 8,192-byte frame limit applies
before dispatch. The target advertises the selected serving profile and
capabilities, bound by its `target_id`; comparison requires the same
backend SHA and per-item limits on both sides.
Readiness uses `startup_timeout_ms` when supplied and `timeout_ms` otherwise.
The canonical workload digest includes the startup field when explicitly set.

`capture_groups` emits `inference-benchmarks.jsonl-batch-capture/v2`.
It retains the canonical workload digest, ready and teardown evidence,
the client offer time for each group, and `started_ns` and `finished_ns`
for each transaction. A decoded worker response carries
`response_received_ns`, sampled after JSON decoding. Replay requires it
to fall within the transaction and strictly before
`started_ns + timeout_ms × 1,000,000`. This is the start sample and the
deadline used by live capture. Both successful replies and typed worker
errors obey the rule. Completion latency still uses `finished_ns`, which
includes the client's response-envelope checks.
[Worked deadline example](../references/theory.md#replay-one-deadline-for-the-whole-buffered-reply)

A typed batch error covers every item in that operation. A transport
failure carries no decoded-response timestamp. A v2 transport timeout
must finish at or after the recorded start plus `timeout_ms`. A pipe
error can finish earlier. A transport failure stops further dispatch
and preserves unattempted lanes and later groups as `not_dispatched`
during replay. The retired worker's teardown has no stop response.
Replay also accepts `inference-benchmarks.jsonl-batch-capture/v1`.
Those captures support interval and output checks with their original
fields. The exact decode time and deadline origin were never recorded.
The workload and comparison report retain their v1 schemas.

`compare_group_captures` validates the capture against the complete
workload, target identity, group inventory, timestamps and responses.
For each retained chat reply, it checks that the full compact UTF-8
encoding plus its newline can fit in the 8,192-byte frame. This applies to
the complete batch envelope and to typed error replies. Decoded fields
establish a minimum size. Live capture enforces the limit on actual bytes.
[Worked byte-count example](../references/theory.md#check-the-byte-bound-after-decoding)

For every successful item, the `data.model` value and any model named
in that item's request must match the ready frame's weight digest.
For each pair it compares ordered token IDs, visible text, finish
reasons and usage. Only complete groups with equal successful outputs
enter the latency distribution. All groups appear in outcome coverage.
Warm-up and clean shutdown are separately visible. Keep a capture digest
from acquisition to verify which evidence file was replayed.

### Replay the completion content

The Python comparator accepts an optional
`replay_completion(request, token_ids, context_tokens)` callable.
It receives the original request, an immutable tuple of generated token
IDs and the worker's context size. Return the rendered prompt length
and visible text. The comparator checks both against every successful
reply, including warm-up and items from a partially successful serial
group. If the callback fails or differs from the response, comparison
fails before producing latency statistics.

Supply a replayer that implements the target's prompt format and binds
the exact tokenizer independently. Replay runs after capture. It does
not contribute to the recorded client interval or change the comparison
schema. The standard CLI uses the structural checks. Lab provides a
separate CLI for the byte-BPE and local Model Serving profile.
[Worked replay example](../references/theory.md#reconstruct-buffered-text-and-prompt-usage) · Lab command (local Lab record `experiments/kv_batch_latency/README.md`)

## The last response and the first item are different questions

For every item in a group, client completion is response arrival minus
the common offer time. Group completion is the last item's completion.
With individual dispatch, later requests include time spent waiting for
earlier ones. With buffered batch dispatch, every item becomes visible
when the single response arrives.

For example, two serial responses arrive 60 ns and 120 ns after offer.
A batch response arrives at 95 ns. The batch finishes the entire group
25 ns sooner, while the first item becomes visible 35 ns later. The
group contributes one paired latency observation. The two item times
help diagnose the tradeoff. The batch frame has one arrival timestamp,
so it supplies no per-item execution or first-token timing.

The experiment uses closed-loop group offers, with one worker and no
externally scheduled queue. The measured interval includes model work,
pipe exchange and host scheduling. Keep offer policy, group sizes and
output expectations fixed and reverse acquisition order to reduce order
confounding. Same-profile repetitions estimate timing variation under
the tested conditions. A sustained arrival workload and an instrumented
memory study require their own measurement designs.
[MLCommons benchmark scenario definitions](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
Lab's matched KV batch study (local Lab record `docs/results/2026/11-20/kv-batch-latency.md`)
