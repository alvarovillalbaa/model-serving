# Bounded JSONL workload capture v1

Last updated: 2026-11-20

The Python API `capture(workload, argv)` takes a validated workload and an
explicit subprocess argument vector. The command
`python -m inference_benchmarks.capture WORKLOAD.json -- WORKER [ARGS...]`
emits the same capture as JSON. Each owned subprocess must implement the
ready, chat and stop frames of the Model Serving local JSONL protocol.
The client launches one independent process per slot and checks that
the ready frames share the target identity and pin the expected model.
For Model Serving's named portable buffered and streaming profiles, the
client recomputes the target digest from the ready fields before offering
warm-up or measured chats. Other compatible workers keep the general
ready contract.
[Target digest and worked example](../references/theory.md#check-what-the-target-digest-identifies)

## Workload

Supply an object with schema `inference-benchmarks.jsonl-workload/v1`:

| Field | Meaning |
| --- | --- |
| `workload_id` | Caller-supplied identity for the frozen workload |
| `expected_model_sha256` | Lowercase SHA-256 for the expected weights |
| `workers` | Number of independent subprocesses, 1–4 |
| `timeout_ms` | Transaction deadline, 1–5,000 milliseconds |
| `startup_timeout_ms` | Optional per-worker readiness budget, 1–30,000 milliseconds. Defaults to `timeout_ms` |
| `warmup` | One chat request per worker before measurement, or null |
| `requests` | 1–64 rows with distinct `request_id`, `offset_ns` and a chat `request` object |

The readiness clock begins when the client starts waiting for the ready
frame after opening the worker's pipes. If readiness expires, capture
cleans up its workers and fails before offering any chats. Warm-up, chat
and stop exchanges use `timeout_ms`.
[Worked startup and request example](../references/theory.md#give-readiness-and-requests-separate-budgets)

Offsets are measured from the start of the closed observation window and can
range from zero to one second. Rows at the same offset form one arrival
group in input order. When a group is offered, only idle, live workers can
take its requests. Extra requests are recorded as `not_dispatched`. A later
group can use workers whose transactions have completed. The measurement
ends when the final dispatched requests terminate.

## Observations

The report retains the [v1 ledger](observation-ledger-v1.md), its summary,
raw worker replies and teardown outcomes. The ledger records the actual
client offer, dispatch and terminal times. Each success requires a reported
completion token count. When a reply also includes `data.token_ids`, it
must be a list of nonnegative signed 64-bit integers whose length equals
`usage.completion_tokens`. A mismatch retains the decoded response and
validation error in the observation, marks the request as an error and
retires the worker. The ledger keeps that buffered request's token count
unknown. Transport failures and typed application errors also keep unknown
partial-token totals. Nonstreaming replies have no first-token timestamp.
Startup and warm-up precede the measured window.
[Worked completion-count example](../references/theory.md#check-completion-usage-against-explicit-token-ids)

A buffered success from a named Model Serving portable profile must be a
`chat.completion`. Its `data.model` and any explicitly requested `model`
must match the ready frame's weight digest. A mismatch follows the same
retirement and unknown-token path as an invalid completion count. Generic
buffered peers use the reportable completion count and envelope checks.
[Worked model attribution example](../references/theory.md#bind-a-completion-to-the-model-it-measures)

The transaction deadline covers writing a request and decoding its
complete response. A frame decoded at or after the deadline times out,
including a frame already buffered by the client. The client retires the
process on timeout, malformed response or identity mismatch so late bytes
cannot satisfy a newer request. [Worked deadline example](../references/theory.md#a-deadline-applies-to-the-decoded-observation)
An application error with a valid frame leaves the worker available.
Live workers get a stop command during teardown. A nonresponsive process
is terminated and reaped within bounded waits. The report records its exit
code and whether forced termination was used.

This contract measures local subprocess replicas. For streaming timing, see
[v2 capture](jsonl-stream-v2.md). HTTP endpoint behavior, hosted cost and
large-scale concurrency require separate capture and acceptance methods.
