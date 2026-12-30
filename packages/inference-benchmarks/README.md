# inference-benchmarks

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Inference benchmarks
<!-- project-family:end -->

Last updated: 2026-12-30

Measure inference workloads against compatible endpoints or runtime adapters, independently of who serves the model.

**Status:** Offline observation analysis and bounded JSONL subprocess capture
are available from source and a local wheel, including client timing for
streamed token events. A separate [HTTP client](docs/specs/http-chat-v1.md)
captures buffered completions from a caller-selected loopback endpoint.

[Paired decision workload](docs/specs/decision-workload.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Independent consumer

The [typed decision comparison](docs/specs/decision-pair-v1.md) pairs
externally scored outcomes against a frozen schedule. Its results are
exploratory, including when all three estimated margins are met.

A user can benchmark an already running third-party or self-hosted endpoint without installing model-serving, owning the model weights, or using Lab. Local-runtime adapters are optional and explicitly configured.

## Start here

Replay the authored example from this checkout with Python 3.11 or later:

```sh
PYTHONPATH=src python3 -B -m inference_benchmarks examples/observation-ledger.json
```

The summary reports 25 successful output tokens per second, a 50% success
rate, and peak concurrency of two. The timeout contributed ten observed partial
tokens. The command consumes timestamps already recorded in the input.

See the [measurement theory](docs/references/theory.md) for the worked example,
the [v1 ledger contract](docs/specs/observation-ledger-v1.md) for the Python and
CLI interfaces, and the [test guide](tests/README.md) for verification.

To run against a compatible local worker, provide a
[JSONL workload](docs/specs/jsonl-capture-v1.md) and the explicit worker
argument vector:

```sh
PYTHONPATH=src python3 -B -m inference_benchmarks.capture WORKLOAD.json -- WORKER ARGS
```

The capture contains raw responses, readiness and teardown receipts, the
closed ledger and its summary. Keep the input workload with the capture to
recover the declared arrival schedule.

Use a [v2 streaming workload](docs/specs/jsonl-stream-v2.md) with the
same command to distinguish first-token arrival, first visible text and
completion.

Use [matched stream comparison](docs/specs/matched-stream-v1.md) to pair
requests across two captures of the same workload. It reports latency for
equal successful streams and retains the unmatched outcomes alongside it.
Use [matched buffered groups](docs/specs/matched-batch-v1.md) to compare
individual and batch dispatch with the same requests, output checks and
client completion boundary.

Read [the specification](docs/specs/README.md),
[implementation blueprint](docs/specs/blueprint.md), and
[scoped backlog](docs/specs/backlog.md) for the planned endpoint harness.

## Local wheel

The wheel exposes `inference-benchmarks` for ledger analysis,
`inference-benchmarks-capture` for an explicitly supplied JSONL worker,
`inference-benchmarks-matched` for matched streams, and
`inference-benchmarks-batch` for matched batches.
Build and verify a local wheel (local Lab record `docs/references/local-wheel-verification.md`)

## Ownership

This component owns versioned workload definitions, load generation and limits,
request/response evidence, client-observed latency and throughput, optional
memory/usage/cost observations, and comparable performance reports.

[model-serving](https://github.com/alvarovillalbaa/model-serving) owns its own
endpoint lifecycle and raw request telemetry. This benchmark consumes that
endpoint like any other compatible target. Generic model quality/safety scoring
stays in open-evals or another explicit evaluation consumer.

## Composition and terms

Lab may assemble pinned releases of this component; this component never
requires Lab or a sibling checkout. Exchanges use explicit versioned artifact
or endpoint references. Optional adapters must declare their own dependencies.

[Source history and relocation map](SOURCES.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. No source recovery, paid job, provider
acceptance, or scientific result is established by these specifications.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
