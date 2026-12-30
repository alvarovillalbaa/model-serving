# model-serving

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model serving
<!-- project-family:end -->

Last updated: 2026-12-30

Run explicit model artifacts behind a versioned local or hosted inference endpoint.

The [offline decision adapter](docs/references/typed-decisions.md) accepts
an explicitly selected readout, checks a pinned artifact and emits a
per-request trace. It opens no sockets and uses no provider.

**Status:** Local CPU workers serve pinned portable weights over stdin and
stdout. The [loopback HTTP endpoint](docs/specs/http-chat-v1.md) exposes the
same buffered decoder to chat clients. Streaming uses the JSONL worker.
Public hosting remains a separate deployment decision.

[Serving and memory estimates](docs/specs/decision-runtime.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Serving and measurement

[Inference benchmarks](packages/inference-benchmarks/README.md) share this repository with serving. Keep benchmark dispatch and aggregation independently usable against external endpoints. Local workers and offline measurement code are available. Supply model artifacts separately. Work on the [paired workload](packages/inference-benchmarks/docs/specs/decision-workload.md) here.

[2027 implementation plan](docs/roadmap/2027.md) · [Import revisions and original pull requests](docs/roadmap/imports.json)

The import records preserve the main tree and the later documentation review tree. The latter is the proposed package snapshot. Compare its Git tree ID with `git rev-parse HEAD:packages/NAME` at the migration revision. History and old revision links remain in the original repository. Review any later changes there before retiring its write path.

## Independent use

A user can load and serve a compatible model or adapter from an external source without installing a training tool or benchmark harness. Clients receive an explicit endpoint/protocol binding.

## Start here

Select the CPU reference source packages for Model Architectures, Model
Tokenizers and Model Data. Then launch a worker with the exact model and
tokenizer files and their independently supplied SHA-256 digests:

```sh
python3 -B -m model_serving --backend cpu-reference \
  --model MODEL.json --model-sha256 MODEL_DIGEST \
  --tokenizer TOKENIZER.json --tokenizer-sha256 TOKENIZER_DIGEST
```

The first stdout line is the ready receipt. Each complete input line is one
command. Run the [protocol example](docs/specs/local-jsonl-v1.md) for chat,
status and stop. The [theory note](docs/references/theory.md) explains prompt
rendering, greedy decoding and token accounting. The [test guide](tests/README.md)
uses known-answer weights and the real subprocess boundary.

Use `python3 -B -m model_serving.streaming` with the same flags to opt into
[JSONL token streaming](docs/specs/stream-jsonl-v2.md).
Use `--backend cpu-kv` on either worker to enable
[request-local KV decoding](docs/references/theory.md#why-cache-identity-matters).
Use `python3 -B -m model_serving.batching --backend cpu-kv` to send up to
four buffered chats in one command and reuse their common token prefix.
[Batch JSONL contract](docs/specs/batch-jsonl-v1.md)

## Local wheel

The wheel supplies `model-serving`, `model-serving-batch` and
`model-serving-stream`. The three commands can display help in an environment
with just the serving wheel. To run the CPU backends, explicitly install
compatible Model Architectures, Model Data and Model Tokenizers wheels in the
same environment. Streaming uses Model Tokenizers for incremental UTF-8 decoding.
Build and verify a local wheel (local Lab record `docs/references/local-wheel-verification.md`)

## Ownership

This component owns model loading/format compatibility, runtime adapters,
endpoint launch/status/stop, request handling, serving resource limits and
observable per-request timing and resource telemetry.

[inference-benchmarks](packages/inference-benchmarks/README.md)
owns workload design, load generation, latency/throughput/memory/cost
measurement methodology and comparative reports. Training/export producers
supply model artifacts; generic evaluation and promotion remain external.

The repository continues the history originally named model-inference; its
canonical name is model-serving.

## Composition and terms

Lab may assemble pinned releases of this component; this component never
requires Lab or a sibling checkout. Exchanges use explicit versioned artifact
or endpoint references. Optional adapters must declare their own dependencies.

[Source history and relocation map](SOURCES.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. No source recovery, paid job, provider
acceptance, or scientific result is established by these specifications.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
