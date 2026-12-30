# Offline observation ledger v1

Last updated: 2026-11-19

Python callers use `inference_benchmarks.summarize_ledger(ledger)` with a
decoded JSON object. It returns a summary dictionary and raises `ValueError`
for invalid input. The [CLI](../../README.md#start-here) takes a single UTF-8
JSON file, rejects duplicate fields, and adds `ledger_sha256` to the report.
It exits with code 1 and emits no report for unreadable or invalid input.

The ledger has exactly these fields.

| Field | Type and meaning |
| --- | --- |
| `schema` | Literal `inference-benchmarks.observation-ledger/v1` |
| `target_id`, `workload_id`, `token_count_rule` | Caller-provided identities, each a nonempty string with no surrounding whitespace |
| `window` | Object with integer `start_ns` and `end_ns`, ordered strictly |
| `requests` | Array of observation objects with the fields below |

| Request field | Type and meaning |
| --- | --- |
| `request_id` | String with the same rules as the caller identities, unique across both phases |
| `phase` | `warmup` or `measurement` |
| `offered_ns` | Timestamp from the common monotonic clock |
| `started_ns`, `finished_ns` | Dispatch and terminal timestamps, or both null for `not_dispatched` |
| `outcome` | `success`, `error`, `timeout`, or `not_dispatched` |
| `output_tokens` | Required total on success, observed partial count or null on failure, null on `not_dispatched` |
| `first_token_ns` | Timestamp in the closed dispatch-to-terminal interval, with a known positive token count, or null |

Timestamps and token counts accept integers in `[0, 2^63 - 1]`. Each
dispatched request satisfies `offered_ns <= started_ns < finished_ns`.
Warm-up arrivals precede the window and any dispatched warm-up finishes by
its start. Measured arrivals fall in `[start_ns, end_ns)`; each dispatched
request has a terminal event by `end_ns`. Capture producers need to choose
a window that includes terminal events. Open requests and windows with
in-flight work spilling over either boundary require a later contract.

The report has schema `inference-benchmarks.observation-summary/v1` and
echoes the three supplied identities and the window. The measured counts
satisfy `offered = started + not_dispatched` and
`started = success + error + timeout`. The warm-up count is separate.
`unknown_token_counts` counts started failures whose observed partial
count is absent. Use it alongside `tokens.observed_partial` to understand
the latter's coverage.

The report divides offered count, successful count, and successful token
count by shared wall-clock seconds. It gives success ratios per started and
per offered request, using null when the relevant denominator is empty.
Peak concurrency counts half-open dispatch-to-finish intervals. Both latency
distributions use nearest-rank p50 and p95 and include a sample count.
Completion latency includes every success. Time to first token includes
successes with a first-token event. An empty distribution has null quantiles.

The CLI digest binds the summary to the exact input bytes. Observations,
clock semantics, identities, and token counts come from the capture producer.
Use the [worked example](../references/theory.md#work-the-example) to check
the measured quantities by hand.
