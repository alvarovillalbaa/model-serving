# model-serving

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model serving
<!-- project-family:end -->

Last updated: 2026-12-26

Run explicit model artifacts behind a versioned local or hosted inference endpoint.

**Status: planned.** This repository contains the product boundary, target
interfaces, inherited requirements, and a scoped implementation backlog. It has
no executable engine or installable package.

[Serving and memory estimates](docs/specs/decision-runtime.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Serving and measurement

[Inference benchmarks](packages/inference-benchmarks/README.md) share this repository with serving. Keep benchmark dispatch and aggregation independently usable against external endpoints. No runtime, benchmark engine, model or measured performance result is included. Work on the [paired workload](packages/inference-benchmarks/docs/specs/decision-workload.md) here.

[2027 implementation plan](docs/roadmap/2027.md) · [Import revisions and original pull requests](docs/roadmap/imports.json)

The import records preserve the main tree and the later documentation review tree. The latter is the proposed package snapshot. Compare its Git tree ID with `git rev-parse HEAD:packages/NAME` at the migration revision. History and old revision links remain in the original repository. Review any later changes there before retiring its write path.

## Independent use

A user can load and serve a compatible model or adapter from an external source without installing a training tool or benchmark harness. Clients receive an explicit endpoint/protocol binding.

## Start here

Read [the specification](docs/specs/README.md),
[implementation blueprint](docs/specs/blueprint.md), and
[scoped backlog](docs/specs/backlog.md). The specification is usable without a
runtime installation; implementation acceptance is still future work.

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
