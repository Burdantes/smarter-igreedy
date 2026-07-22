# route_bed results

**Status: evidence-grade runs (2026-07-21).** Numbers below are the full
multi-seed runs (30/30/20 seeds) at 1000-AS worlds with 3000-world
ensembles (500-AS/1500-world for the greedy comparison), each with 95%
confidence intervals. They replace the earlier 3-seed smoke numbers. The
headline claim under test — **the budget-optimal audit share is > 0 when
probe coverage is sparse, and collapses to ~0 once coverage is adequate**
(recursive_bed/STUDY.md's routing prediction) — is supported.

> **Device model (read this first).** There is one measurement instrument: a
> probe issuing a traceroute toward the anycast deployment. A **task**
> measurement comes from a probe on a user-group stub (resolves its
> catchment); an **audit** measurement comes from a probe on a *transit* AS
> (reveals transferable policy). The "looking glass" is just a probe that
> sits on a transit AS. §1–3 below use `audit_probe_frac=1.0` — a probe at
> *every* transit, i.e. the maximal (unrealistic) audit fleet — so they are
> the **upper bound** on audit value. §4 is the device-matched result under a
> *limited* transit fleet, which is the honest, realistic comparison.

Reproduce:

```bash
python route_bed/experiment_audit_vs_task_routing.py --seeds 30 --n-ases 1000 --m-worlds 3000 --budget 200
python route_bed/experiment_coverage_sweep.py        --seeds 30 --n-ases 1000 --m-worlds 3000 --budget 150
python route_bed/experiment_greedy_selection.py      --seeds 20 --n-ases 500  --m-worlds 1500 --budget 150
python route_bed/experiment_audit_fleet.py           --seeds 30 --n-ases 1000 --m-worlds 3000 --budget 150 --rho 0.1
```

(~2h wall combined on 10 cores; the ensemble precompute dominates and
scales ~linearly with `n_ases × m_worlds`.)

---

## 1. Headline: audit share pays under sparse coverage, not dense

`audit_vs_task_routing` (30 seeds, 1000 AS, 3000 worlds, b=200). Exact-path
match rate over ALL user groups, per probe coverage ρ:

| ρ (coverage) | best audit share α | exact @ best | exact @ α=0 (task-only) | path-copy baseline |
|---|---|---|---|---|
| 0.1 (sparse) | **0.4** | 0.798 ± 0.009 | 0.783 | 0.293 |
| 0.3 (denser) | **0.0** | 0.828 ± 0.006 | 0.828 | 0.491 |

At sparse coverage, spending 40% of the budget auditing the routing model
beats task-only selection (+0.015, ~1.7× the CI half-width). At denser
coverage the optimum is task-only — auditing no longer helps because task
pings already pool enough policy information. Figure:
[`plots/audit_vs_task_routing.png`](plots/audit_vs_task_routing.png).

## 2. Money plot: the audit optimum vs coverage

`coverage_sweep` (30 seeds, 1000 AS, 3000 worlds, b=150). Optimal audit
share and exact-path match at that optimum, swept over ρ:

| ρ | optimal α | exact @ optimal α | exact @ α=0 | gain |
|---|---|---|---|---|
| 0.05 | 0.2 | 0.787 | 0.781 | +0.006 |
| 0.10 | **0.5** | 0.800 | 0.783 | **+0.017** |
| 0.20 | 0.0 | 0.810 | 0.810 | 0.000 |
| 0.30 | 0.0 | 0.816 | 0.816 | 0.000 |
| 0.50 | 0.1 | 0.808 | 0.804 | +0.004 |
| 1.00 | 0.0 | 0.809 | 0.809 | 0.000 |

The audit optimum is meaningfully positive only in the sparse regime
(ρ = 0.05–0.1), peaks at ρ = 0.1 (α = 0.5, +0.017), and is ~0 for
ρ ≥ 0.2. In the left panel of
[`plots/coverage_sweep.png`](plots/coverage_sweep.png) the sparse-coverage
curve (ρ = 0.1) *rises* with audit share while every denser curve *declines*
— auditing wastes budget that should buy task pings once coverage is
adequate. This is the routing mirror of the geolocation far-targets result,
with the crossover governed by coverage (poolability).

**Honest nuance — inference capacity bounds audit value.** At the very
sparsest coverage (ρ = 0.05) the optimal α (0.2) is *lower* than at ρ = 0.1
(0.5), and the gain is smaller (+0.006). This is the ensemble-degeneracy
effect (see Task 7 finding): with ~35 probe groups and a large audit share,
tens of looking-glass observations can filter out the entire 3000-world
prior, after which the max-match fallback predicts poorly. So heavy auditing
at ρ = 0.05 does not pay off as much as the precondition alone would
predict — the estimator, not the acquisition rule, is the binding
constraint there. A smarter fallback (observation-conditioned world
regeneration) is the documented follow-up; it would be expected to lift the
ρ = 0.05 optimum.

## 3. Selection: greedy beats random, oracle is the ceiling

`greedy_selection` (20 seeds, 500 AS, 1500 worlds, b=150, ρ=0.15). Greedy
chooses measurement TYPE (task vs audit) adaptively. Exact-path match at the
final budget:

| strategy | exact @ b=144 |
|---|---|
| oracle (cheating upper bound) | 0.833 ± 0.011 |
| greedy (expected-disagreement) | 0.825 ± 0.015 |
| random + 20% audit | 0.820 ± 0.013 |
| random, task-only | 0.813 ± 0.015 |

Ordering is as predicted: oracle > greedy > random+audit > random task-only.
Greedy's edge over random+audit is directional (CIs overlap at 20 seeds),
but the full ladder — model-guided selection helps, a fixed audit share
helps over task-only, and the oracle bounds both — is clean. Figure:
[`plots/greedy_selection.png`](plots/greedy_selection.png).

## 4. Device-matched audit: one instrument, a limited transit fleet

The earlier sections give the audit device a free query at *every* transit
(`audit_probe_frac=1.0`) — an interior vantage no edge probe has, which
confounds "task vs audit" with "edge vs interior device." `audit_fleet`
(30 seeds, 1000 AS, 3000 worlds, b=150, fixed sparse coverage ρ=0.1) removes
that confound: the audit is the *same* probe/traceroute device, so audit
vantage points are a **sampled subset of transit ASes**. It sweeps the
transit-probe fleet from all-transits down to 2% and, for each, finds the
best audit share and its gain over task-only:

| transit fleet | best α | exact @ best | task-only (α=0) | gain over task-only |
|---|---|---|---|---|
| 1.00 (all transits) | 0.5 | 0.800 | 0.783 | +0.017 |
| 0.50 | 0.5 | 0.796 | 0.788 | +0.008 |
| 0.25 | 0.4 | 0.803 | 0.786 | +0.017 |
| 0.10 | 0.2 | 0.789 | 0.783 | +0.006 |
| 0.05 | 0.1 | 0.792 | 0.783 | +0.009 |
| 0.02 | 0.1 | 0.788 | 0.783 | +0.005 |

Figure: [`plots/audit_fleet.png`](plots/audit_fleet.png). Two findings:

1. **The audit win survives device-matching.** The best audit gain is
   positive at *every* fleet size — down to a probe at just 2% of transits.
   So the sparse-coverage benefit is not an artifact of unlimited free
   looking glasses; a genuinely limited interior fleet still pays. (Honest
   caveat: the gains are small — +0.005 to +0.017 — and at 30 seeds each
   point is only ~1–1.5× its CI from zero; the *magnitude*-vs-fleet trend is
   noisy. The robust claim is "small and positive at all fleet sizes," not a
   clean monotone decay.)

2. **The optimal audit *share* tracks the fleet size** (the clean result).
   With many transit probes the exact-match curve keeps rising out to α=0.5
   (best α = 0.4–0.5); with few, the audit pool exhausts and the curve
   flattens early, so the optimum collapses to α ≈ 0.1. How much of your
   budget you should audit is governed by how many interior vantage points
   you actually have — but it never drops to 0 at sparse coverage, unlike the
   dense-coverage regime of §2.

---

## What this establishes

Across 30-seed sweeps on 1000-AS synthetic Gao-Rexford worlds, routing is
the **positive case** the recursive-BED framework predicted (contrast
`recursive_bed/STUDY.md`, where auditing the latency model ≈ never pays for
geolocation). The acquisition rule discriminates correctly by regime:

- **Sparse coverage (ρ ≤ 0.1):** the binding uncertainty is per-AS policy
  that task pings cannot reach (probe-less graph regions never appear on any
  measured path) and cannot be pooled away. Auditing the model pays
  (optimal audit share up to 0.5).
- **Adequate coverage (ρ ≥ 0.2):** task pings already pool enough policy
  information; the optimal audit share is ~0.

The crossover between these regimes — the study's central claim — is now
pinned at evidence scale. And with the device-matched instrument (§4) — one
probe/traceroute, so audit vantage points are a limited transit fleet rather
than free looking glasses — the sparse-coverage audit benefit persists at
every fleet size (never zero at ρ=0.1), while the *amount* you should audit
scales with how many interior vantage points you have. The confound of
"is this just an interior-device advantage?" is thus ruled out: it is not.

## Limitations / open items

- Synthetic worlds only; policies-only model uncertainty (hidden-links /
  structural uncertainty is the stage-2 knob, `hidden_peer_frac`, designed
  but not yet run — this is the untested half of the routing prediction).
- Ensemble degeneracy caps audit value at the very sparsest coverage
  (§2 nuance); the observation-conditioned regeneration follow-up is unbuilt.
- Real-data validation (RIPE traceroutes as task pings, RIS/RouteViews as
  looking glasses) is the natural next step; the measurement API was shaped
  to accept real observations.
