# Measure latency and throughput without changing the question

Last updated: 2026-11-21

These definitions explain the [offline observation summary](../specs/observation-ledger-v1.md)
and [local JSONL capture](../specs/jsonl-capture-v1.md).

## Check what the target digest identifies

A worker's `server_id` identifies one process. In Model Serving's portable
profiles, `target_id` identifies the immutable readiness fields shared by
instances of the same configuration. Hash the canonical JSON for the
profile, model and tokenizer digests, backend digest, context limit,
output limit, and request limit. The streaming profile adds its protocol
and EOS token ID. Two processes can share a target ID and have distinct
server IDs.

Suppose a captured response still has the same `é` output and token IDs,
but the ready record now names a different backend under the original
target ID. Recomputing the digest detects the mismatch. Live capture
stops before warm-up or measurement. Matched replay stops before counting
the response as evidence for that backend. The check validates the
relationship between the declared fields and their digest. Artifact pins
and the caller's trust in the worker remain separate.
[Model Serving readiness contract](../../../../docs/specs/stream-jsonl-v2.md) · Lab verification (local Lab record `docs/results/2026/11-20/portable-readiness-digest.md`)

## Bind a completion to the model it measures

The ready frame identifies the model loaded by a worker. The response
envelope identifies the request and worker instance. The completion's
`model` field identifies the weights to which its output and usage are
attributed. These fields answer separate questions during validation.

Suppose a worker advertises weight digest A and returns a valid envelope,
three token IDs, and a matching count. Its completion names digest B.
Counting those three tokens as a success for A would join a latency and
throughput sample to the wrong target. The portable buffered client keeps
the decoded reply as evidence, retires the worker, and leaves the output
count unknown. A stream can retain token events it had already validated
as observed partial output. They contribute no successful tokens.

If the request explicitly names digest B, a success naming digest A also
fails. A compatible Model Serving worker returns a typed request error in
that case. A typed error can leave the worker available for another chat.
[Serving reply contract](../../../../docs/specs/local-jsonl-v1.md#chat-response) · Lab handoff and replay (local Lab record `docs/results/2026/11-20/serving-completion-identity.md`)

## Time measurements have boundaries

Completion latency is elapsed time between a declared request-start event and
the declared completion event. Time-to-first-token ends at the first observed
output token; a transport chunk is not necessarily one model token. Record how
the adapter maps events and how empty output, failures, and non-streaming replies
are handled. Client observations include transport/queue effects and cannot be
relabeled as model compute time.

Use a monotonic elapsed-time clock for intervals. Python's
[`perf_counter`](https://docs.python.org/3/library/time.html#time.perf_counter)
provides that kind of clock; its absolute origin is not meaningful. An injected
clock can test arithmetic deterministically, but cannot measure real performance.

### A deadline applies to the decoded observation

The capture client samples a start time and adds the allowed duration. It
accepts a complete decoded frame only if the clock is strictly below that
deadline. With a 5 ms budget, suppose the pipe becomes readable at 4.8 ms
and the client finishes decoding at 5.2 ms. The request times out, even
though the worker wrote a valid response.

If two valid token frames were already decoded before the deadline, they
remain observed partial output. The prefix can contain an EOS token if the
terminal frame arrives too late. A buffered response supplies no completed
token count in this example. This distinction matters when comparing
throughput or latency across streaming and buffered clients.

### Give readiness and requests separate budgets

A local worker must load its model and emit a ready frame before the
client can offer work. Suppose readiness starts at 0 ms and the frame
decodes at 800 ms. A workload with `startup_timeout_ms: 1500` can start
measurement. If its first request starts at 820 ms and `timeout_ms` is
100, the reply must finish decoding before 920 ms. A reply at 919 ms is
eligible and one at 920 ms times out. A new request starts a new interval.

If the startup field is omitted in this example, the 100 ms budget also
applies to readiness and the client fails before it offers the request.
Startup and warm-up precede the measured window. Keeping the two settings
in the workload makes that distinction reproducible in matched stream
and batch comparisons.
Real-worker and authored-clock verification (local Lab record `docs/results/2026/11-21/benchmark-readiness-budget.md`)

### Reconstruct the deadline from the captured start

Suppose a stream starts at 20 ms with a 5 ms timeout. The bytes must be
decoded before 25 ms. A terminal decoded at 24.999999 ms is eligible
even if validation finishes at 25.1 ms. A terminal decoded at 25 ms is
too late. Tokens decoded earlier still count toward the observed prefix.
This is the difference between admitting a frame and measuring the time
to finish the whole client transaction.

An offline reader can enforce this rule when the saved timestamp is the
same start sample used to calculate the deadline. Legacy matched captures
recorded a start and began the timeout at a second, unrecorded sample.
They retain the event ordering and summary checks. Current captures use
one origin so the same interval controls both acquisition and replay.
[Matched capture contract](../specs/matched-stream-v1.md) · Lab verification (local Lab record `docs/results/2026/11-21/matched-stream-replay-deadline.md`)

### Replay one deadline for the whole buffered reply

A buffered batch has one decoded frame for all its items. Suppose the
group is offered at 18 ms, the transaction starts at 20 ms and the timeout
is 5 ms. A complete frame decoded one nanosecond before 25 ms is eligible.
If the client finishes checking the response envelope at 25.1 ms, every
item's measured completion from offer is 7.1 ms. A decode at 25 ms is too
late and supplies no completed items. A typed error uses the same deadline
and contributes outcome coverage without a latency sample.

Serial dispatch starts a separate timeout for each reply. Both profiles
measure item completion from the same group offer, so serial items later
in the group also include the wait behind earlier items. Recording decode
time separately from transaction finish keeps replay faithful to both
the deadline and the latency definition.
[Buffered replay contract](../specs/matched-batch-v1.md) · Lab verification (local Lab record `docs/results/2026/11-21/matched-batch-replay-deadline.md`)

### A timeout must reach its deadline

For a transaction starting at 20 ms with a 5 ms timeout, the deadline is
25 ms. A transport timeout can finish at 25 ms or later. A timeout with a
finish of 24.999999 ms records an outcome that the saved clock cannot support.
The client checks the monotonic clock again when a pipe wait returns empty.
If time remains, it waits for readiness using that remaining interval.

The same boundary has two uses. A decoded frame is eligible strictly
before the deadline. An elapsed timeout requires the deadline to have
arrived. In a stream, three tokens decoded before 25 ms can still count
as a lower bound when the client times out at 25 ms. With a five-token
reservation, the other two tokens remain reserved. Changing the finish to
one nanosecond earlier makes the record ineligible for that accounting.
Budget handoff example (local Lab record `docs/results/2026/11-21/benchmark-timeout-finish.md`)

### Check the byte bound after decoding

Live capture can count the actual bytes before parsing JSON. Replay has
the decoded fields, so it can calculate a lower bound on the original size.
It uses compact JSON with literal UTF-8 where possible and adds one byte
for the newline. The original line could have included extra whitespace
or escaped more characters. The archive cannot recover those choices.
[JSON strings and character encoding, RFC 8259](https://www.rfc-editor.org/rfc/rfc8259.html#section-7)

Suppose a response occupies 400 bytes with an empty message, including
the newline. Each literal `é` adds two UTF-8 bytes. A message of 3,896 such
characters fits in exactly 8,192 bytes, while appending one ASCII character
makes the reply impossible to receive under the cap. The six ASCII bytes
in the JSON escape `\u00e9` would also represent `é`. Counting those escapes
in an archive could wrongly reject a reply captured with literal UTF-8.

The bound applies to a complete line. Three individually small batch items
can exceed it together. A stream can also have individually small token
events followed by an oversized terminal that repeats the entire text.
The token events can remain observable if the terminal fails. Only a valid
terminal can make that response a successful timing sample.
Lab boundary checks and archived replay (local Lab record `docs/results/2026/11-20/inference-replayed-frame-bounds.md`)

## Throughput uses one shared window

```text
output-token throughput = observed output tokens / measurement-window seconds
success rate            = successful requests / attempted requests
```

Suppose five requests are attempted in one two-second window. Four complete
with 50 tokens each and one times out. Successful output throughput is
`200 / 2 = 100 tokens/second`; request success is `4 / 5 = 80%`.
This does not establish good answer quality or full provider billing coverage.
Record partial output and failures explicitly under the chosen accounting rule.

Summing overlapping per-request durations and using that sum as wall time gives
a different quantity. A fast test with one request does not establish sustained
throughput under concurrency. Declare workload scheduling, warmup, queueing,
caching, token counts, and measurement-window boundaries before comparisons.

### Check completion usage against explicit token IDs

The Lab's byte tokenizer uses IDs `195` and `169` for the visible character
`é`. The worker then emits end-token ID `259`. The buffered reply carries
three IDs and reports three completion tokens, even though the visible
answer contains one character.
[Model Serving completion contract](../../../../docs/specs/local-jsonl-v1.md#chat-response)

Suppose the same reply reports two completion tokens because its usage
calculation omits the end token. The explicit list still contains three IDs.
Accepting that reply would put a conflicting count in the throughput
numerator and add its duration to the successful latency distribution.
The benchmark records an error with an unknown token count and retains the
decoded reply for diagnosis. A worker that supplies only valid usage can
still contribute a worker-reported count.
[Buffered capture and compatibility](../specs/jsonl-capture-v1.md#observations)

### Reconstruct buffered text and prompt usage

Two workers can both report the same incorrect text and the same
balanced token totals. Pairing alone detects disagreement between
workers. To check the observation, render the request with the
pinned tokenizer and the declared chat layout, and decode the retained
generated IDs. Compare the results with each worker's response before
using their times.

For a one-byte user message with no BPE merges, the local prompt has
five tokens. They are BOS, the user role marker, the message byte,
the end-of-message marker and the assistant role marker. A worker
that reports six prompt tokens can also report a consistent total, so
addition alone cannot detect the discrepancy. The generated IDs
`[195, 169, 259]` represent two UTF-8 bytes for `é` and the EOS marker
in this vocabulary. The response contains one visible character and
three completion tokens. An ID sequence consisting of byte 195 alone
cannot finish as valid UTF-8.

The replayer uses retained request and response data after capture.
Matching text and counts establishes that those records agree with
the named codec. Model quality requires a separate task evaluation.
[Buffered comparison contract](../specs/matched-batch-v1.md#replay-the-completion-content)

## Percentiles require a declared convention

For sorted successful latencies `x_1 ... x_n`, a simple nearest-rank quantile is
`x_ceil(p*n)` for `0 < p <= 1`. With `[0.1, 0.2, 0.3, 0.4]` seconds, this
convention gives p50 `0.2` and p95 `0.4`. Interpolated conventions can differ;
name the one used. Four samples give a coarse tail estimate, not a precise
prediction of future p95.

If that list excludes a timeout, label it a successful-request distribution
and report timeout count/limit separately. Treating a censored timeout as a
successful latency or dropping it from every denominator changes the question.
An empty distribution has no quantile; absence is not zero latency.

## Pair the same request before reducing

Suppose the reference latencies for requests A, B and C are
`[100, 20, 30]` ns and the candidate latencies are `[100, 110, 40]` ns.
The marginal p50 values differ by 70 ns. Subtracting within each request
first gives `[0, 90, 10]` ns, whose p50 is 10 ns. The two calculations ask
different questions. The paired one asks how the corresponding requests
changed. [NIST paired observations](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm)

Freeze the actual prompts, output limits and arrival plan. Even equal
completion counts can hide different tokens or a different stop reason.
The [matched profile](../specs/matched-stream-v1.md) therefore reports
latency samples for equal streams and preserves the changed and unsuccessful
pairs in the coverage counts.

For a local experiment, a time block can include reference then candidate,
or candidate then reference. Balancing those orders reduces dependence on
which backend runs first. A same-backend pair under the same procedure shows
how much timing can move with no intentional backend change. Four such
blocks give a descriptive control, with limited resolution for tail or
confidence estimates. [NIST block design](https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm)

## Warm-up belongs to a worker instance

A warm-up can initialize process-local state before the measurement window.
Consider two workers, A and B. Two warm-up rows document one attempt per
worker only if the first row names A and the second names B. If both rows
name A, a later request routed to B can still encounter its first-use costs.
Equal measured output would leave that difference invisible.

In a local capture, the readiness roster fixes the worker for each warm-up
index. If A finishes at `40 ns`, B's warm-up must be offered at `40 ns` or
later. Replaying these assignments and intervals checks that a comparison
used the declared setup. A dispatched error still records an attempt. Check
its outcome before assuming the worker finished warming up. All the times
here refer to one capture's client clock.
[Matched stream contract](../specs/matched-stream-v1.md) · Two-worker Lab check (local Lab record `docs/results/2026/11-20/matched-stream-warmup.md`)

### Warm-up can exhaust a request quota

Give a worker two chat slots and send a warm-up with an invalid output
limit. The worker admits the request before validating it, so the warm-up
uses one slot and emits no tokens. The first measured request uses the
second slot. The next two measured requests both receive `unavailable`
before generation. They increase the count of dispatched measurement
errors, and the worker still reports two attempts when stopped.

In a comparison with a four-slot worker that produces the same output
on the first measured request, only that request can contribute a paired
latency sample. Replacing an exhausted response with a genuine successful
stream from the four-slot worker would add a sample if replay checked
only output equality and timing. The quota rule ties the response to the
specific worker's attempt history. If the pipe fails before the client
decodes a frame, replay cannot infer whether the command reached the worker.
[Producer quota contract](../../../../docs/specs/stream-jsonl-v2.md) · Paired Lab check (local Lab record `docs/results/2026/11-25/matched-stream-request-quota.md`)

## One dispatch per worker in a simultaneous group

The benchmark samples its available workers once per arrival group.
Suppose it offers requests `Z`, `A`, and `M` in that order at the same
workload offset, and roster workers 0 and 2 are available. `Z` goes to
worker 0, `A` goes to worker 2, and `M` is dropped. Even if worker 0
finishes before the thread for worker 2 starts, the dispatcher never
returns to worker 0 for that group. The group models one simultaneous
offer with no queue.

Relabelling `A` as dropped and giving its response to `M` keeps the
aggregate success count and can preserve every token. It changes which
requests contribute paired latency samples. Replay checks the dispatched
prefix and increasing worker order before reporting those samples.
Separate arrival groups can reuse a worker. The saved frame and timing
records alone cannot recover exactly when a worker's future became
available between groups.
[Matched stream contract](../specs/matched-stream-v1.md) · Lab overload test (local Lab record `docs/results/2026/11-20/matched-stream-admission-order.md`)

## An open-loop offer cannot wait for a worker

Suppose a new request is offered at 100 ms. Its assigned worker finishes
validating the previous response at 101 ms, and the next request starts at
103 ms. The execution intervals are disjoint and peak concurrency is one.
Yet the only worker was busy when the request arrived. In a system with a
queue the request could wait. The capture samples idle workers before each
offer and drops work it cannot dispatch from that snapshot.

If the previous request finishes at 99 ms instead, the timestamps are
consistent with immediate admission and a later thread start at 103 ms.
Equal timestamps are also consistent because the clock can give successive
operations the same reading. The saved finish and offer bound what could
have happened. The exact instant the earlier future became available is
outside those observations.

Checking the offer boundary keeps a queued success from entering paired
latency samples that assume this drop policy. Dropped requests contribute
to offered-load and success-per-offered counts, while paired latency uses
requests that succeeded with identical output in both arms.
[Matched stream contract](../specs/matched-stream-v1.md#check-scheduling-and-lifecycle) · Lab regression (local Lab record `docs/results/2026/11-25/matched-stream-offer-boundary.md`)

## Transport failure retires a worker

Suppose worker A emits one validated token, then its client read times out
before a terminal frame. The token remains observed partial output. The
dispatcher retires A because a later frame could still belong to that first
request. Worker B can receive the next request. The saved capture supports
a successful pair for that request only if it records the actual worker that
served it. Moving B's unchanged token and timing records to A would create
a dispatch with no available worker.

A valid terminal `error` closes its request and confirms how many tokens
the worker emitted. The worker can accept a later request and answer a
stop command. An instance retired by a transport failure has no stop response.
Its process may already have exited by the time the client attempts to abort
it, so its teardown can record `forced: false`.
[Matched stream contract](../specs/matched-stream-v1.md) · Real two-worker check (local Lab record `docs/results/2026/11-20/matched-stream-worker-retirement.md`)

The meaning of an error depends on when it occurs. `invalid_request` and
`unavailable` occur before decoding, so their only compatible token count
is zero. `model_output_error` can occur after a token has been emitted. For
example, a request can exhaust its one-token cap after the first byte of `é`.
The terminal then confirms one token even though the visible text is empty.
If that terminal says `invalid_request`, the token event is still an observed
prefix and the client lacks a valid final count. A four-token reservation
therefore keeps three tokens reserved until final usage is known.
Worked capture and settlement (local Lab record `docs/results/2026/11-20/stream-terminal-settlement.md`)

## Reserve the requested output before counting success

A chat request reserves its maximum output before decoding. With worker
context `C`, prompt tokens `P`, and requested output `R`, a successful
request must satisfy `P + R <= C` when the worker advertises its context.
The output cap advertised in readiness also bounds `R`. EOS can shorten
the observed sequence without changing either admission check.

Suppose the worker advertises 24 context tokens. A reported prompt of 21
and an output budget of 4 reserve 25 positions. Early EOS after three
tokens gives internally consistent usage of `21 + 3 = 24`.
The reservation still requires 25 positions. A prompt of 20 would fit
exactly with the same budget.

Capture keeps the three validated token events as partial output when
it rejects the terminal. They contribute zero successful output tokens
and zero completion-latency samples. The matched reader uses the same
rule when a saved capture claims success.
Live and archived examples (local Lab record `docs/results/2026/11-20/stream-context-reservation.md`)

## Verify when token bytes become text

The byte-BPE tokenizer expands each token ID into one or more bytes.
The incremental UTF-8 decoder retains a lead byte until the required
continuation arrives. For example, decimal 195 is hexadecimal `C3`,
the lead byte of a two-byte UTF-8 character. Decimal 169 is `A9`.
Together they decode to `é`. With EOS ID 259, the three recorded text
deltas are empty, `é`, and empty. The second token event therefore sets
`first_text_ns`. The first event still sets `first_token_ns`.

Moving `é` to the first event preserves joined text, usage and token IDs
and shifts the apparent first-text time. A decoder with the pinned
tokenizer reconstructs each delta and detects this shift. A request can
also emit only the lead byte before failing. That byte is a valid
recorded token prefix. Finalizing the same prefix as a successful stream
would leave an unfinished character.

The matched comparator can replay a fresh decoder per request after
capture. This keeps decoder verification outside the measured transaction.
[Replay contract](../specs/matched-stream-v1.md#replay-text-against-the-tokenizer) · Real-worker checks (local Lab record `docs/results/2026/11-25/stream-text-replay.md`)

## Work the example

The [authored ledger](../../examples/observation-ledger.json) has a two-second
measurement window. One request starts at zero and completes at 1 second with
50 tokens. A second starts at 0.5 seconds and times out at 2 seconds after 10
observed tokens. Only the first request completes successfully, so successful
output throughput is `50 / 2 = 25` tokens/second. Dividing by the sum of
individual request durations would give `50 / (1 + 1.5) = 20`, which
uses a denominator of aggregate request time. The offered load is `2 / 2 = 1`
request/second. Successful requests complete at a rate of
`1 / 2 = 0.5` completions/second.

Peak concurrency is two over the overlap from 0.5 seconds until 1 second.
The only successful completion takes 1 second, so both completion quantiles
are 1 second with sample count one. Its first observed token arrives at
0.1 seconds. A timeout's partial output remains in a separate total and its
one attempt still contributes to both success-rate denominators. For a third
arrival that never dispatches, the success fractions would be `1/2` per
started request and `1/3` per offered request.

Replay the [CLI example](../../README.md#start-here), then set the timeout's
`output_tokens` and `first_token_ns` to null in a separate copy. Partial
tokens reported drop to zero and the unknown-count field becomes one.
Successful throughput, concurrency, and latency remain the same.

## Measurement checks

With three idle workers and four arrivals in the same group, at most
three requests dispatch. If two return valid responses and one returns
an error, success is `2/3` per started request and `2/4` per offered
request. Two two-token responses supply four completion tokens. The
duration denominator is the measured window, including the final drain.
Actual replies can be scored separately, so four completed tokens can
coexist with zero exact answers.

The worker's execution interval and the client's completion interval
have different boundaries. Client latency also includes writing the
request, parsing the reply and process scheduling. Worker instances are
independent here, so the experiment measures this local process setup.
The [streaming example](../specs/jsonl-stream-v2.md) reconstructs first-token
latency and first visible text from separate client timestamps.

| Behavior | Independent tiny example |
| --- | --- |
| Event timing | Inject timestamps with a known interval; reject reversed/missing events rather than inventing durations |
| Throughput | Overlapping authored requests use a common two-second window and sum to exactly 200 counted tokens |
| Quantiles | Unsorted four-item input gives the declared p50/p95; zero samples remain unavailable |
| Failure accounting | Timeout/error/partial outputs stay attached to stable request IDs and all attempts remain countable |
| Workload bounds | Requested concurrency, byte/request/duration caps stop dispatch and teardown does not lose in-flight outcomes |
| Provenance | Target, workload, tokenizer/token-count rule and measurement version remain bound to the result |

Transport fixtures can establish harness logic; real target/runtime observations
are required for a performance report. A useful first experiment freezes prompt
and output-length distributions, runs one authorized local target at several
bounded concurrency levels, and reports success rate alongside latency and token
throughput. Do not infer GPU memory, exact remote revision, or billed cost from
client timing. The serving owner emits raw runtime telemetry; this owner defines
the comparison methodology. Quality differences require an external evaluation.
