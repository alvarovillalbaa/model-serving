# Buffered chat batches over JSONL

Last updated: 2026-11-21

Launch `python3 -B -m model_serving.batching --backend cpu-kv` with the
same pinned model and tokenizer arguments as the buffered worker. This
entry point requires Model Architectures batch generation. The ready
frame advertises `profile: portable-cpu-jsonl-batch/v1` and
`max_batch_items: 4`. The target digest binds both. The worker also
handles `chat`, `status`, and `stop` with their existing frame shapes.
[Artifact and transport requirements](local-jsonl-v1.md)

```jsonl
{"id":"pair","operation":"chat_batch","request":[{"messages":[{"role":"user","content":"A"}],"max_tokens":4},{"messages":[{"role":"user","content":"AB"}],"max_tokens":2}]}
{"id":"done","operation":"stop"}
```

Send one to four complete buffered-chat inputs in `request`. Their
prompt lengths and budgets may differ. The worker checks every item and
passes the ordered rendered token IDs to the architecture. Prefix sharing
starts at position zero in this one batch. Finishing one item leaves the
other items' budgets and stop conditions independent.

A successful `model-serving.jsonl-batch-response/v1` carries the outer
request ID and `server_id`. `data.items` contains one buffered completion
per request, in input order. Each item reports raw token IDs, prompt and
completion counts, visible text, and the finish reason. An EOS contributes
one completion token and is omitted from visible text. `data.timing`
reports elapsed generation plus response decoding for the full batch and
has `first_token_ns: null`.

The client separately measures when it decodes the complete reply. Its
deadline covers transfer and client decoding, even when the worker's own
execution interval fits inside the client's time budget. The one buffered
reply gives the client one observation time for all its items.
[Client benchmark boundary](../../packages/inference-benchmarks/docs/references/theory.md#replay-one-deadline-for-the-whole-buffered-reply)

The attempt budget counts chat items. An admitted batch consumes a slot
for every item, including when a later item fails validation. An invalid
array size or one exceeding the remaining item budget consumes no slots.
The worker emits a single error frame and no item data on validation,
generation, output decoding, or response-size failure. Both command and
response frames use the 8,192-byte limit. Stop and status remain available
at the request budget.

This profile uses local pipes and a single buffered command at a time.
Each batch owns its cache lifetime. Continuous scheduling, streaming of
batch items, and hardware performance have separate acceptance scopes.
[Model Architectures method](https://github.com/alvarovillalbaa/model-pretraining/blob/main/packages/model-architectures/docs/references/kv-decoding.md#share-an-exact-prefix-within-one-batch) ·
Observed Lab handoff (local Lab record `docs/results/2026/11-19/kv-prefix-batch.md`)
