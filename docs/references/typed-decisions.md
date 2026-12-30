# Offline typed decisions

The [runtime design](https://github.com/alvarovillalbaa/model-serving/blob/e87075aeba3cf860d9be6717742c10299b55ddc1/docs/specs/decision-runtime.md)
separates evidence collection from external scoring. The local adapter runs one
caller-selected trusted module in the current process. The duration rule is
an analytic baseline. It has no weights, tokenizer, sampling or model cache.
The module validates the exact artifact and refuses other model types.

With the Model Architectures and Model Serving source packages available
independently, the following exercises the complete typed contract.

```python
from hashlib import sha256
from model_architectures import decisions
from model_serving.decisions import DecisionRuntime

runtime = DecisionRuntime()
raw = decisions.rule_artifact()
pin = "86d2f61977f0ae0ac14fc325e893852309f1980e6bce40247909551340206103"
assert sha256(raw).hexdigest() == pin
runtime.load(raw, expected_sha256=pin, adapter=decisions)
try:
    case = decisions.revision_case("case-1", before=3, after=5)
    receipt = runtime.request(case)
    assert receipt["response"]["answers"][0]["chosen"] == "increase"
finally:
    runtime.unload()
```

The loader verifies at most 64 KiB of artifact data before handing it to the
explicit module. A failed replacement leaves the prior readout active. Unload
drops the runtime's references. Readouts receive a private request copy and
return initial and refinement durations in nanoseconds. Validators check
both request and output. A failed call returns a null response and a stage
code without private exception text. The trace carries the request ID,
canonical input SHA-256, artifact SHA-256 and warmup flag. Keep IDs opaque.
The trace omits raw text. Do not retain the separate response by default.

Elapsed time covers the in-process call including validation and input
hashing. Individual phase durations need not sum to elapsed time. Unmeasured
queueing, tokenization, fallback, memory and energy stay null. Client
transport, scheduled arrivals, cost accounting and model quality belong to
the benchmark and evaluation owners. Loopback process binding, model-backed
typed decisions, device telemetry and deployment remain open.

`memory_projection` consumes a validated family manifest and the total live
token count. The ideal BF16 cache per token uses two bytes per scalar times
two for keys and values times layers, KV heads and head width. For lab-32b
this gives 380,928 bytes per token or 11.625 GiB across eight 4,096-token
slots. This arithmetic excludes paging, quantization metadata, activations
and runtime overhead. The helper does no provisioning.

Run `PYTHONPATH=src python3.12 -B -m unittest discover -s tests/unit -p 'test_decisions.py'`
to check the adapter independently.
