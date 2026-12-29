# Serving plan for the five model sizes and typed decisions

[Serving contract](README.md) · [Architecture definitions](https://github.com/alvarovillalbaa/model-architectures/blob/main/docs/specs/family.md) · [Decision experiment](https://github.com/alvarovillalbaa/model-architectures/blob/main/docs/specs/decision-model.md) · [Benchmark owner](https://github.com/alvarovillalbaa/inference-benchmarks/blob/main/docs/specs/decision-workload.md) · [Program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

**Planned first adapter.** Load one local artifact by hash, bind a loopback-only process, validate one request and report one reproducible measurement. No implicit downloads, cloud fallback or deployment. The runtime exposes lifecycle and raw timings. A separate benchmark supplies the workload and interprets observations.

## Provisioning estimates

| Nominal size | BF16 weights, GB | Packed 4-bit weights, GB | BF16 full KV allocation, KiB/token/sequence |
|---|---:|---:|---:|
| 300M | 0.60 | 0.15 | 20 |
| 1B | 2.01 | 0.50 | 40 |
| 3B | 5.95 | 1.49 | 84 |
| 7B | 13.98 | 3.49 | 144 |
| 32B | 64.00 | 16.00 | 372 |

Projection for the specified causal shapes only. Decimal GB use total unique parameters × bytes per weight. Four bits assumes ideal packing of all weights. Add actual scale, zero-point, nonquantized modules, activations, workspace, routing buffers and runtime costs. The conservative full-cache formula is `2 × layers × KV_heads × 128 × 2 bytes` per token. Multiply by allocated live tokens, including prefixes and output. For example, 32B with eight independent 4,096-token slots reserves 11.625 GiB of BF16 KV before paging overhead. Measure retained positions for depth routing. A bidirectional decision encoder has a different activation and state-cache profile.

## Ordered implementation

1. **Artifact contract.** Pin architecture, tokenizer, checkpoint, tied head, quantization metadata, special tokens, numerical precision, expert mapping and routing policy. Reject unsupported architectures with a clear error. A dense CPU reference is useful for parity checks. Never silently replace a sparse model with a dense runtime.
2. **Decision contract.** Receive one state and a list of typed questions with unique question and option IDs. Return ordered IDs, normalized probabilities, chosen option or explicit abstention, evidence span IDs and error status. Record the input truncation policy. Provide an explicit adapter for the benchmark harness when the native model does not speak chat. Keep transport and parsing overhead visible on both sides.
3. **Correctness.** Match reference logits within a frozen precision-specific tolerance, cached versus uncached generation and prefill versus incremental route decisions. Assert no suffix-dependent routing in a causal decoder. Test question isolation, order changes and malformed inputs. Pin revisions and clear state on unload. Keep cache keys scoped to the authorized input, tokenizer, model, configuration and security domain.
4. **Profiles.** First compare identical hardware and precision. Then test batch size, attention kernels, chunked prefill, KV precision, weight quantization and tensor/expert parallelism one change at a time. Compare an optimized dense control. Measure memory residency, utilization, dispatch, synchronization, imbalance and dropped tokens. For depth routing compare executed work to a masked dense reference. Fewer mathematical operations can still take more wall time.
5. **Evidence.** Emit aggregate and per-request timing events for queue, tokenization, initial read, optional refinement, validation and fallback. Include errors, warm-up flag, peak memory, device energy when measurable, batch shapes and token counts. Join with external scores through opaque IDs. Do not retain raw inputs by default. Validate unload, reload and rollback on failure.

**Exit criterion.** A second operator can reproduce one end-to-end trace, recover after a failed model load, and distinguish runtime gains from architecture gains. Passing this check does not satisfy the [discovery thresholds](https://github.com/alvarovillalbaa/inference-benchmarks/blob/main/docs/specs/decision-workload.md).
