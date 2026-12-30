"""Offline accounting for a fixed decision workload and externally scored outcomes."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean

from .metrics import _require_fields, _require_identifier, _require_count


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _pin(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")


def _number(value, name):
    if type(value) not in (int, float) or not 0 <= value < 2**63:
        raise ValueError(f"invalid {name}")
    return value


def _schedule(plan):
    _require_fields(plan, {"schema", "scorer_sha256", "timeout_ns", "currency",
                           "requests", "conditions_sha256"}, "workload")
    if plan["schema"] != "decision-workload/v1":
        raise ValueError("unknown workload")
    _pin(plan["scorer_sha256"])
    _pin(plan["conditions_sha256"])
    _require_identifier(plan["currency"], "currency")
    _require_count(plan["timeout_ns"], "timeout")
    if not plan["timeout_ns"] or type(plan["requests"]) is not list or not plan["requests"]:
        raise ValueError("empty workload or timeout")
    requests = {}
    state_families = {}
    for item in plan["requests"]:
        _require_fields(item, {"request_id", "input_sha256", "family", "state", "seed",
                               "block", "scheduled_ns", "decisions"}, "request")
        for key in ("request_id", "family", "state", "block"):
            _require_identifier(item[key], key)
        _pin(item["input_sha256"])
        if state_families.setdefault(item["state"], item["family"]) != item["family"]:
            raise ValueError("state crossed task families")
        for key in ("decisions", "scheduled_ns", "seed"):
            _require_count(item[key], key)
        if not item["decisions"] or item["request_id"] in requests:
            raise ValueError("empty or duplicated request")
        requests[item["request_id"]] = item
    return requests


def _ledger(plan, schedule, arm):
    _require_fields(arm, {"workload_sha256", "artifact_sha256", "fixed_cost", "observations"}, "arm")
    if arm["workload_sha256"] != fingerprint(plan):
        raise ValueError("workload pin mismatch")
    _pin(arm["artifact_sha256"])
    if arm["fixed_cost"] is not None:
        _number(arm["fixed_cost"], "fixed_cost")
    if type(arm["observations"]) is not list:
        raise ValueError("expected observations")
    rows = {}
    for row in arm["observations"]:
        _require_fields(row, {"request_id", "input_sha256", "outcome", "validated_ns",
                              "variable_cost", "score"}, "observation")
        rid = row["request_id"]
        _require_identifier(rid, "request_id")
        if rid not in schedule or rid in rows or row["input_sha256"] != schedule[rid]["input_sha256"]:
            raise ValueError("unexpected, duplicated or changed request")
        spec = schedule[rid]
        if row["outcome"] not in ("ok", "invalid", "timeout", "error", "rejected", "missing"):
            raise ValueError("unsupported outcome")
        if row["variable_cost"] is not None:
            _number(row["variable_cost"], "variable_cost")
        elapsed = 0
        if row["validated_ns"] is not None:
            _require_count(row["validated_ns"], "validated_ns")
            elapsed = row["validated_ns"] - spec["scheduled_ns"]
            if elapsed <= 0:
                raise ValueError("response before arrival")
        score = row["score"]
        if row["outcome"] == "ok":
            if not 0 < elapsed <= plan["timeout_ns"]:
                raise ValueError("missing or late validation")
            _require_fields(score, {"scorer_sha256", "correct", "covered", "critical",
                                    "workflow", "brier"}, "external score")
            if score["scorer_sha256"] != plan["scorer_sha256"]:
                raise ValueError("external evaluator mismatch")
            for key in ("correct", "covered"):
                _require_count(score[key], key)
            if not score["correct"] <= score["covered"] <= spec["decisions"]:
                raise ValueError("impossible coverage")
            if type(score["workflow"]) is not bool or type(score["critical"]) is not bool:
                raise ValueError("missing workflow or critical flag")
            if _number(score["brier"], "brier") > 2:
                raise ValueError("invalid multiclass Brier")
        elif score is not None:
            raise ValueError("failed request cannot carry a successful score")
        rows[rid] = (elapsed, score, row["variable_cost"])
    result = []
    for rid, spec in schedule.items():
        elapsed, score, cost = rows.get(rid, (0, None, None))
        result.append((spec, elapsed if score else max(plan["timeout_ns"], elapsed), score, cost))
    return result


def _percentile(samples, p):
    return sorted(samples)[max(0, math.ceil(len(samples) * p) - 1)] if samples else None


def _summary(rows, fixed_cost):
    totals, hits = defaultdict(int), defaultdict(int)
    valid = []
    costs, correct, covered, workflow, critical, brier = [], 0, 0, 0, 0, 0
    for spec, elapsed, score, cost in rows:
        key = spec["family"]
        totals[key] += spec["decisions"]
        if cost is not None:
            costs.append(cost)
        if score:
            hits[key] += score["correct"]
            correct += score["correct"]
            covered += score["covered"]
            workflow += score["workflow"]
            critical += score["critical"]
            brier += score["brier"] * spec["decisions"]
            valid.append(elapsed)
    rates = {group: hits[group] / total for group, total in totals.items()}
    volumes = {}
    for volume in (10_000, 1_000_000, 100_000_000):
        volumes[str(volume)] = None
        if fixed_cost is not None and len(costs) == len(rows) and correct:
            volumes[str(volume)] = (fixed_cost * len(rows) / volume + math.fsum(costs)) / correct
    return {
        "requests": len(rows), "failures": len(rows) - len(valid),
        "decisions": sum(totals.values()), "correct": correct, "families": rates,
        "accuracy": fmean(rates.values()), "critical_requests": critical,
        "workflow": workflow / len(rows), "coverage": covered / sum(totals.values()),
        "brier": brier / sum(totals.values()) if len(valid) == len(rows) else None,
        "p95_ns": _percentile([entry[1] for entry in rows], .95),
        "valid_latency_ns": {str(p): _percentile(valid, p / 100) for p in (50, 95, 99)},
        "cost_per_correct": volumes,
    }


def _effects(left, right):
    baseline, candidate = [arm["cost_per_correct"]["1000000"] for arm in (left, right)]
    return {"accuracy_gain": right["accuracy"] - left["accuracy"],
            "p95_ratio": right["p95_ns"] / left["p95_ns"],
            "cost_ratio": candidate / baseline if baseline and candidate is not None else None}


def _resample(left, right, arms, draws, seed):
    """Crossed paired clusters. State draws are stratified within each task family."""
    cells = defaultdict(list)
    families = defaultdict(set)
    blocks, seeds = set(), set()
    for i, (spec, *_) in enumerate(left):
        family, state, block, trial = (spec[k] for k in ("family", "state", "block", "seed"))
        cells[family, state, block, trial].append(i)
        families[family].add(state)
        blocks.add(block)
        seeds.add(trial)
    if (len(seeds) < 3 or len(blocks) < 3 or min(map(len, families.values())) < 2
            or len(cells) != len(seeds) * len(blocks) * sum(map(len, families.values()))):
        return None
    rng = random.Random(seed)

    def sample(items):
        return rng.choices(sorted(items), k=len(items))

    values = defaultdict(list)
    for _ in range(draws):
        times, trials = sample(blocks), sample(seeds)
        indices = [i for family, states in families.items() for state in sample(states)
                   for block in times for trial in trials for i in cells[family, state, block, trial]]
        reports = [_summary([rows[i] for i in indices], arm["fixed_cost"])
                   for rows, arm in zip((left, right), arms)]
        for key, value in _effects(*reports).items():
            if value is not None:
                values[key].append(value)
    alpha = .05 / 3
    return {key: _percentile(values[key], alpha if key == "accuracy_gain" else 1 - alpha)
            if len(values[key]) == draws else None for key in ("accuracy_gain", "p95_ratio", "cost_ratio")}


def _below(value, floor):
    # Subtracting two ratios can round an inclusive two-point gain below 0.02.
    return value < floor and not math.isclose(value, floor, rel_tol=0, abs_tol=1e-14)


def compare(plan, baseline, candidate, *, draws=0, seed=42):
    """Report one offline comparison. Never authorize a discovery or promotion."""
    schedule = _schedule(plan)
    arms = (baseline, candidate)
    left, right = [_ledger(plan, schedule, arm) for arm in arms]
    a, b = [_summary(rows, arm["fixed_cost"]) for rows, arm in zip((left, right), arms)]
    _require_count(draws, "draws")
    _require_count(seed, "seed")
    if draws and not 1000 <= draws <= 100_000:
        raise ValueError("use zero or 1000 to 100000 paired draws")
    bounds = _resample(left, right, arms, draws, seed) if draws else None
    concerns = []
    if any((y[2] or {}).get("critical") and not (x[2] or {}).get("critical")
           for x, y in zip(left, right)):
        concerns.append("new_critical_failure")
    if any(_below(b["families"][k], v - .02) for k, v in a["families"].items()):
        concerns.append("family_regression")
    for field in ("workflow", "coverage"):
        if b[field] < a[field]:
            concerns.append(field)
    if a["brier"] is None or b["brier"] is None or _below(a["brier"] + .005, b["brier"]):
        concerns.append("brier_missing_or_worse")
    if bounds is None or None in bounds.values():
        concerns.append("incomplete_joint_bounds")
    elif _below(bounds["accuracy_gain"], .02) or _below(.8, max(bounds["p95_ratio"], bounds["cost_ratio"])):
        concerns.append("joint_margin")
    return {"schema": "decision-pair/v1", "scope": "exploratory", "workload_sha256": fingerprint(plan),
            "arm_sha256": [fingerprint(arm) for arm in arms],
            "currency": plan["currency"], "baseline": a, "candidate": b,
            "artifacts": [arm["artifact_sha256"] for arm in arms], "effects": _effects(a, b),
            "seed": seed, "draws_requested": draws, "paired_bounds": bounds, "concerns": concerns}


def _unique(pairs):
    item = dict(pairs)
    if len(pairs) != len(item):
        raise ValueError("duplicate JSON field")
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workload", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        records = [json.loads(p.read_bytes(), object_pairs_hook=_unique)
                   for p in (args.workload, args.baseline, args.candidate)]
        print(json.dumps(compare(*records, draws=args.draws, seed=args.seed), allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
