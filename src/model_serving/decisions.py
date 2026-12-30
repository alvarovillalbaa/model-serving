"""In-process, offline typed-decision adapter. No listener or implicit model access."""

from copy import deepcopy
from hashlib import sha256
import json
from math import prod
from time import perf_counter_ns


def memory_projection(manifest, *, live_tokens):
    """Ideal weight packing and unpaged BF16 K/V estimates, in bytes."""
    if (type(manifest) is not dict or manifest.get("schema") != "model-architectures.family/v1"
            or type(manifest.get("model")) is not dict or type(manifest.get("tensors")) is not dict
            or type(live_tokens) is not int or live_tokens < 0):
        raise ValueError("family manifest and nonnegative live token count required")
    model = manifest["model"]
    for field in ("parameters", "layers", "kv_heads", "head_dim"):
        if type(model.get(field)) is not int or model[field] < 1:
            raise ValueError("invalid causal model dimensions")
    total = model["parameters"]
    shapes = list(manifest["tensors"].values())
    if (total < 300459008 or manifest.get("parameters") != total
            or any(type(s) is not list or not s or any(type(d) is not int or d < 1 for d in s) for s in shapes)
            or sum(map(prod, shapes)) != total):
        raise ValueError("tensor inventory does not match model size")
    kv = 4 * model["layers"] * model["kv_heads"] * model["head_dim"]
    return {"bf16_weight_bytes": total * 2, "ideal_int4_weight_bytes": (total + 1) // 2,
            "bf16_kv_bytes_per_token": kv, "bf16_kv_bytes": kv * live_tokens,
            "live_tokens": live_tokens, "observed": False}


class DecisionRuntime:
    """One trusted caller-selected adapter at a time, with rollback on load failure."""

    def __init__(self):
        self._active = None

    def status(self):
        return {"ready": self._active is not None,
                "artifact_sha256": self._active[0] if self._active is not None else None}

    def load(self, raw, *, expected_sha256, adapter):
        if (type(raw) is not bytes or not 1 <= len(raw) <= 65536
                or sha256(raw).hexdigest() != expected_sha256):
            raise ValueError("artifact size or digest mismatch")
        if not all(callable(getattr(adapter, k, None)) for k in ("validate_request", "validate_response", "load")):
            raise ValueError("decision adapter must validate both sides of the request")
        run = adapter.load(raw)
        if not callable(run):
            raise ValueError("adapter did not return an executable readout")
        self._active = (expected_sha256, adapter, run)
        return self.status()

    def unload(self):
        self._active = None
        return self.status()

    def request(self, request, *, warmup=False):
        if self._active is None:
            raise RuntimeError("no loaded decision artifact")
        if type(warmup) is not bool:
            raise ValueError("warmup must be a boolean")
        pin, adapter, run = self._active
        started = perf_counter_ns()
        timings = {"queue": None, "tokenization": None, "initial_read": None,
                   "refinement": None, "validation": None, "fallback": None}
        trace = {"schema": "model-serving.decision-trace/v1", "request_id": None,
                 "artifact_sha256": pin, "input_sha256": None, "warmup": warmup,
                 "truncation": "reject", "timings_ns": timings, "questions": None,
                 "input_tokens": None, "device_energy_j": None, "peak_memory_bytes": None}
        stage = "invalid_request"
        response = None
        try:
            adapter.validate_request(request)
            raw = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            trace.update(request_id=request["request_id"], input_sha256=sha256(raw).hexdigest(),
                         questions=len(request["questions"]))
            validated = perf_counter_ns()
            stage = "readout_failed"
            measured = {}
            candidate = run(deepcopy(request), measured)
            finished = perf_counter_ns()
            stage = "invalid_response"
            adapter.validate_response(request, candidate)
            if (set(measured) != {"initial_read", "refinement"}
                    or any(type(n) is not int or n < 0 for n in measured.values())
                    or sum(measured.values()) > finished - validated):
                raise ValueError("invalid phase measurements")
            timings.update(measured)
            timings["validation"] = validated - started + (perf_counter_ns() - finished)
            response = candidate
            trace.update(status="ok", error=None)
        except Exception:
            # A caller adapter may include private text in its exception message.
            trace.update(status="error", error=stage)
        trace["elapsed_ns"] = perf_counter_ns() - started
        return {"response": response, "trace": trace}
