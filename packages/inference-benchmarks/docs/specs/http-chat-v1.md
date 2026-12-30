# Buffered HTTP measurement

Last updated: 2026-12-26

Supply an authorized, already running HTTP server on 127.0.0.1. Set the
port, declared target ID and model in this example to the values supplied
by the endpoint owner. Keep prompts and captured responses local.

```json
{
  "schema": "inference-benchmarks.http-chat/v1",
  "target_id": "replace-with-server-target-id", "model": "replace-with-model-id",
  "port": 8000, "timeout_ms": 2000, "concurrency": 2, "warmup": 1,
  "requests": [
    {"id": "warm", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2},
    {"id": "sample", "messages": [{"role": "user", "content": "Go"}], "max_tokens": 2}
  ]
}
```

Run `PYTHONPATH=src python3 -B -m inference_benchmarks.http_chat WORKLOAD.json`
or await `capture(plan)` in that module. The client uses one new connection per
POST to `/v1/chat/completions` with temperature zero and streaming off. It sends
1–128 requests, with a warm-up prefix followed by at least one measured
request. The client waits for each wave of 1–8 concurrent calls to finish
before offering the next. The deadline covers connect through validated reply
for each call, up to 10 seconds. Request bodies are capped at 8 KiB. Plain
responses require a single Content-Length up to 16 KiB, without chunking,
redirects or compression. No proxy or credentials are read.

The capture retains the plan, exchanges, status and available response
evidence, the [ledger](observation-ledger-v1.md) and its summary. The
workload digest covers the schedule and inputs, excluding target, model and
port. Verify runtime provenance independently before comparing targets.
Only matching successful completions with internally consistent usage
contribute tokens. The denominator includes failures and timeouts. First-token
latency, memory and cost are unmeasured. Use JSONL streaming for token times.
The CLI exits 1 on any unsuccessful exchange including warm-up, and 2 on
invalid input. The client never launches or stops the endpoint.
