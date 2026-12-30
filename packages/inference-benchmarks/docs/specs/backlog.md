# Inference benchmark backlog

Last updated: 2026-12-26

The [v1 offline report](observation-ledger-v1.md) summarizes supplied request
observations. [Local JSONL capture](jsonl-capture-v1.md) measures actual
subprocess workers with explicit arrivals, bounds and teardown.

- [x] Freeze a small versioned workload and one [local HTTP endpoint binding](http-chat-v1.md).
- [x] Define local JSONL streaming, latency, token counting, warm-up and sampling rules.
- [x] Define measurement rules for buffered loopback HTTP.
- [x] Implement bounded dispatch with actual outputs, timeouts and error evidence.
- [x] Execute bounded local JSONL dispatch and retain actual responses and terminal outcomes.
- [x] Aggregate latency percentiles, throughput and observed concurrency from a closed ledger.
- [ ] Add optional memory/usage/cost observation adapters with unknown coverage preserved.
- [ ] Compare independently supplied targets using matched workload/protocol identities.
- [ ] Attach external quality evaluation references for quantization/adaptation comparisons.
- [ ] Prove independent installation, transport-fixture correctness, limits and inspectable reports.
- [ ] Run an authorized real target before claiming measured model performance.

Endpoint launch, status, request execution and stop belong to
[model-serving](https://github.com/alvarovillalbaa/model-serving).
