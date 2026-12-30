# Observation summary tests

Last updated: 2026-11-21

From the component checkout, run:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

The T1 cases cover interval ordering, overlapping requests, ties at the
timestamp boundary, two quantile sample sizes, absent first-token events,
empty and failure-only windows, unknown output counts, warm-up, request
ordering, and v1 schema validation. The T2 cases call the real CLI with
temporary authored inputs and check exact byte provenance, determinism and
failure output. The capture suite exercises real subprocess pipes with
scripted responses, simultaneous arrival drops, timeouts, response identity
and teardown. The tests use the Python 3.11+ standard library.
The decoded-frame boundary test uses an authored clock just before, at, and
after the deadline. It exercises a complete response already in the
client's buffer.
The startup-budget checks verify both deadline origins and process cleanup
when readiness expires. The pipe fixtures use a separate startup allowance
so their request timeout cases can reach a ready worker.
The CLI wrappers use a separate wall-clock guard for interpreter startup
and test cleanup. The workload and the authored clock set the deadlines
asserted by the tests.
[Worked startup and request example](../docs/references/theory.md#give-readiness-and-requests-separate-budgets)

The stream capture tests cover capability checks, event identity and order,
terminal consistency, and deadlines that span the entire transaction.
They distinguish empty text deltas, partial output, a known zero-token
application error, and unknown output after a transport failure. They also
check when a worker can serve a later arrival and when it must be retired.

The matched-stream tests use known intervals, reordered ledger rows, distinct
clock origins, changed output, partial failure and dropped requests. They
also check workload and tokenizer pins, impossible arrival and worker timing,
and capture and comparison through the module CLI. The two-worker cases check
that each warm-up is dispatched in roster order. A duplicate worker, a missing
dispatch and an early offer fail replay. A failed application-level warm-up
remains recorded, and a workload can explicitly omit warm-up.
Reuse of a worker across groups checks the prior finish one nanosecond
before, at, and after the new offer, with disjoint execution intervals in
all three cases. Both historical and current capture envelopes are covered.
[Offer boundary example](../docs/references/theory.md#an-open-loop-offer-cannot-wait-for-a-worker)
Retirement cases reject dispatch and stop responses from a worker after a
transport failure, including when the ledger rows are reordered. A valid
terminal error can be followed by a successful request on the same worker.
The v2 capture boundary tests move a success terminal, an error terminal
and the token prefix of a timed-out request by one nanosecond on each
side of the deadline. They keep comparison of v1 captures and a late
client validation finish as positive controls.
[Deadline example](../docs/references/theory.md#reconstruct-the-deadline-from-the-captured-start)

The batch suite checks exact client-clock arithmetic, group and item outcomes,
worker readiness, timeout teardown, changed output, forged transcripts and
both module CLI entry points. Both serial and batch replay test decoded
success and error frames one nanosecond before, exactly at and after their
deadline. A later transaction finish still contributes to latency if the
response itself was eligible. Lab runs both serving profiles and checks
that the two pinned v1 acquisitions still reproduce their original reports.
[Batch measurement contract](../docs/specs/matched-batch-v1.md)

The frame-bound checks use real pipes with compact UTF-8 replies at 8,192
and 8,193 bytes, including the newline. Replay rejects oversized success
and error replies, oversized tokens in a retained partial stream, and a
terminal that cannot fit all the text from smaller token events. Lab
checks the aggregate reply with three items from a real batch worker.
[Byte-count example](../docs/references/theory.md#check-the-byte-bound-after-decoding)

HTTP endpoints and installed package distribution need separate evidence.
