# Paired decision accounting

[December workload](https://github.com/alvarovillalbaa/inference-benchmarks/blob/41fa1638a5cae18e0169858c43fe678205a134dd/docs/specs/decision-workload.md) · [Executable example ledgers](../../tests/unit/test_decisions.py)

Run `python3 -B -m inference_benchmarks.decisions workload.json baseline.json candidate.json`
with this package available. The tool reads three local JSON records. It
does not run models or score answers. Each arm pins the same workload with
`fingerprint(plan)`, SHA-256 of sorted compact JSON in Python's default
ASCII escaping, no final newline.

| Record | Contents |
|---|---|
| Workload | `schema=decision-workload/v1`, scorer and operating conditions SHA-256, currency, common timeout in ns and a nonempty scheduled request list |
| Request | Unique request ID, visible input digest, family, underlying state ID, block, training seed, scheduled time in ns, number of decisions |
| Arm | Workload and artifact pins, fixed cost or null, observation list |
| Observation | Matching request ID and digest, outcome, validation finish in the schedule clock, variable cost or null, external score or null |
| Score for an ok response | Scorer pin, correct and covered decision counts, critical incident flag, end-to-end workflow success flag and mean multiclass Brier score |

Use measured requests only, retaining the warmup separately. Assign a unique
ID to every arrival including repeats. Keep related questions together in the
same state. Freeze hardware, execution settings, error ceiling, pricing and
coverage policy in the conditions digest. The caller must separately verify
the original external scores, bindings and real operating conditions.

A missing observation remains scheduled, carries no successful decisions
and has unknown cost. An invalid, rejected, missing, timed-out or errored
response contributes at least the fixed timeout to p95. The other quantiles
use only validated responses. A valid target indicating insufficient
evidence can earn credit. An abstention outside the scoring policy cannot.
Missing score coverage makes the calibration comparison inconclusive.

For 18 scheduled requests with four correct decisions each, fixed cost of
1,000 currency units and variable cost of 0.1 per request, the 1M lifetime
estimate is `(1000/1000000 + 0.1) / 4 = 0.02525` per correct decision.
Unknown costs or zero correct decisions produce null. Report amortized
costs at 10k, 1M and 100M lifetime requests. Use each training, search,
conversion, hosting and review cost once.

With `--draws 10000 --seed 42` the comparison resamples states within
families and independent crossed time blocks and training seeds. The
same sampled indices apply to both arms. Incomplete grids, fewer than
three blocks or seeds, or a family with fewer than two states yield no
bounds. The one-sided percentile limits divide 0.05 across three primary
effects for one comparison. Undefined draws prevent a cost bound.
Family regression, workflow, coverage, new critical failures and Brier
checks are descriptive. No power result, search correction, uncertainty
on the guardrails, operational acceptance or independent replication is
inferred. Even an empty concern list is exploratory.
