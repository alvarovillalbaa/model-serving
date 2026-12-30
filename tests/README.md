# Local serving tests

Last updated: 2026-11-19

Select the CPU reference source modules and run from the component checkout:

```sh
PYTHONPATH=src:../model-pretraining/packages/model-architectures/src:../model-data/packages/model-tokenizers/src:../model-data/src python3 -B -m unittest discover -s tests -v
```

T2 tests use authored weights and real subprocess pipes. They cover pin
rejection, readiness, instance identity, status, known greedy output,
EOS and length accounting, unsupported and oversized requests, request limits,
invalid reserved-token output and shutdown.

The streaming tests check that a token frame is flushed before the next
generation step, including a frame with an empty text delta. They also check
the UTF-8 boundary, EOS accounting, prefix preservation on error, request
limits, and parity with the buffered worker through real processes.
The KV-specific tests check that the cached backend requires the architecture
iterator, prefills once per chat and waits for each stream flush before
advancing. The Lab comparison (local Lab record `experiments/kv_decoding/README.md`)
exercises both worker entry points with pinned, history-sensitive weights.
The batch tests compare ragged completions against individual responses and
check profile identity, item budgets, EOS accounting and all-or-error output.
[Batch protocol](../docs/specs/batch-jsonl-v1.md)
