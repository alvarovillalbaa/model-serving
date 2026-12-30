# Local HTTP chat

Last updated: 2026-12-26

Select the [same packages and pins](local-jsonl-v1.md) as the buffered
worker. Replace its module name with `model_serving.http_chat`.

```sh
python3 -B -m model_serving.http_chat --backend cpu-kv \
  --model "$MODEL" --model-sha256 "$MODEL_PIN" \
  --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOKENIZER_PIN" --max-requests 8
```

Read the single JSON line on stdout. It identifies the server instance,
model, tokenizer, runtime, request caps and full chat URL. Keep stdin open.
In another terminal set `URL` to that exact URL and `MODEL_PIN` to the same
weights digest. Use synthetic text on a trusted single-user machine.

```sh
curl --noproxy '*' -H 'Content-Type: application/json' --data \
  "{\"model\":\"$MODEL_PIN\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":2}" "$URL"
```

The OpenAI-compatible subset accepts one buffered, greedy completion at
`POST /v1/chat/completions`. The model field is mandatory. Temperature must
be zero and streaming false when present. The original context, role and
1–8 token limits apply. Requests use a single Content-Length, plain JSON,
at most 8,192 body bytes and the advertised Host. Browser origins are refused.
The worker serializes inference and closes each connection. The five-second
connection deadline interrupts I/O. It cannot interrupt CPU computation.

`GET /status` on the same origin returns the identity and current budget.
The endpoint binds only 127.0.0.1. Any local process can consume the budget.
Invalid chat inputs consume an attempt and return 400, an exhausted worker
returns 429, and undecodable output returns 500. Transport failures before
dispatch consume no attempts. Replies include token IDs, usage, completion
text and execution timing. Time to first token stays unknown.

Send `stop` followed by a newline on the owner's stdin, or close stdin.
In Python, `with model_serving.http_chat.endpoint(worker) as binding`
closes the socket and stops the worker on exit. Load a fresh pinned worker
for a new session. Never expose this development listener publicly.
