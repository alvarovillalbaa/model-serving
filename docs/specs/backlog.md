# Serving backlog

Last updated: 2026-12-26

The [local JSONL worker](local-jsonl-v1.md) covers the bounded CPU path.
The [original mixed backlog](../sources/pre-expansion/backlog.md) is historical.

- [x] Choose one model format, local runtime and documented request protocol.
- [x] Check portable weights and tokenizer compatibility using pinned bytes.
- [x] Implement launch, status, stop and resource-bounded request handling.
- [x] Return actual model output and typed execution failures.
- [x] Emit duration and token usage with unavailable timing fields preserved.
- [x] Load different portable models in separate worker processes and prove teardown.
- [x] Implement and verify a [local OpenAI-compatible buffered HTTP path](http-chat-v1.md).
- [ ] Add optional cloud/public adapters only after access, safety and budget gates.

Workload generation, concurrency sweeps, performance statistics and comparative
reports are maintained in
[inference-benchmarks](https://github.com/alvarovillalbaa/inference-benchmarks).
