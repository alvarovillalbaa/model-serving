# Local streamed JSONL capture v2

Pass an `inference-benchmarks.jsonl-stream-workload/v2` object to
`python -m inference_benchmarks.capture WORKLOAD.json -- WORKER [ARGS...]`.
Use the [v1 workload fields and limits](jsonl-capture-v1.md) and set
`stream: true` on every chat request, including warm-up if configured.
The worker must advertise `model-serving.jsonl-stream/v2`, an EOS ID and
a maximum of one to eight output tokens. Each worker has its own process.
Set the optional `startup_timeout_ms` to give readiness a separate budget
from the streamed transaction. Matched captures bind this field when it
appears in the workload.

The report has schema `inference-benchmarks.jsonl-stream-capture/v2` and
keeps the [v1 observation ledger and reducer](observation-ledger-v1.md).
The ledger's token count rule is `client-validated-token-events/v2`.
Each dispatched request preserves its validated `token_events` as
`{received_ns, frame}` entries, plus `first_text_ns` and the
`terminal_received_ns` when a valid terminal arrives. A valid success
terminal agrees with the observed IDs, emitted count, joined text,
finish reason and usage. Any worker durations in that terminal use the
worker's own clock.

The terminal's `data.model` and any explicitly requested model must match
the ready frame's weight digest. Matched replay checks that same linkage.
[Model attribution example](../references/theory.md#bind-a-completion-to-the-model-it-measures)

Successful usage reports a positive prompt token count. The requested
`max_tokens` must fit the worker's advertised output cap. If readiness
declares a context limit, the prompt plus the requested maximum must fit
it even after an early EOS. An inconsistent success terminal is a
transport error. The client retires the worker and keeps its validated
token events as partial output.
[Worked reservation example](../references/theory.md#reserve-the-requested-output-before-counting-success)

Client times all use one monotonic clock. The first-token latency is
`first_token_ns - started_ns`, where `first_token_ns` comes from the
first validated token event, even when its text delta is empty. The first
visible text timestamp comes from the first nonempty delta. Completion
latency uses `finished_ns - started_ns` and includes terminal validation.

For example, suppose a request starts at 20 ms and its first two token
events arrive at 21 and 23 ms. If the second event completes `é`, the
first-token latency is 1 ms and first visible text takes 3 ms. If
terminal validation completes at 25 ms, completion latency is 5 ms.
One success gives a single sample for both first-token percentiles.
Warm-up and failed attempts are excluded from the successful latency
samples. Failed attempts retain any observed first-token timestamp in
their individual records.

The current capture measures the deadline from the saved client
`started_ns`, before the write. The deadline is
`started_ns + timeout_ms × 1,000,000` in nanoseconds. The client samples
the clock once after decoding each frame. It accepts the frame only before
the deadline and uses that same sample for its token or terminal timestamp.
The `finished_ns` sample includes subsequent validation and can exceed
the decode deadline for an accepted terminal.
A valid terminal error leaves the worker available and confirms the observed
event count, including zero. `invalid_request` and `unavailable` occur before
generation and require zero token events. Any error terminal with a nonempty
prefix requires a valid requested `max_tokens` within the worker's output cap.
If the transport times out, closes or sends an invalid frame, the worker is
retired. The ledger counts any validated prefix as partial output. With no
validated token and no valid terminal, the output count is unknown. EOS is
counted once, as a token with an empty delta.

This measurement covers local process scheduling and pipes. HTTP streaming,
hosted runtimes, long workloads and production latency need separate evidence.
