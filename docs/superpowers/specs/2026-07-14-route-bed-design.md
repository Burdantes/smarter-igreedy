# route_bed — task vs. audit measurement for anycast route prediction

**Date:** 2026-07-14
**Status:** approved design, pre-implementation
**Location:** new self-contained folder `route_bed/` (structure mirrors `recursive_bed/`)

## Why this study

`recursive_bed/STUDY.md` established that for IP geolocation, auditing the
latency model almost never pays, and stated the precondition under which
auditing *should* pay:

> Auditing pays iff the binding, reducible uncertainty lives in a model
> component that (a) task measurements cannot already determine by pooling,
> and (b) cannot be fixed more cheaply by an external structural prior.

It then predicted that **routing inference** is a domain that satisfies the
precondition: routing policy is *non-poolable* (an AS's policy cannot be
averaged out of target measurements) and *structurally uncertain* (a missing
topological dependency changes the inference). This study instantiates the
same task/audit machinery in routing to test that prediction — the expected
**positive case** of the recursive-BED thesis.

Strategy: synthetic first (controlled world, fully known ground truth,
mirrors how `recursive_bed` proved the mechanism synthetically before real
mesh runs), with interfaces designed so real data (RIPE Atlas traceroutes,
route collectors) can slot in later.

## The problem, formally

**World.** A synthetic AS-level graph `G = (V, E)` with Gao-Rexford business
relationships (customer–provider, peer–peer), both **known to inference**.
An anycast prefix is announced from `K` sites; each site is homed to a
distinct set of upstream ASes. Ground-truth routing is a deterministic
function `routes = BGP(G, θ)` where **θ is the unknown policy vector**:

- per-AS tie-break ranking over its neighbors (random permutation), and
- with probability `p_dev` per AS, a local-pref deviation from the default
  customer > peer > provider class ordering (e.g., a specific preferred
  neighbor for this prefix regardless of relationship class).

**User groups** are the stub ASes. The **answer** is each group's full AS
path to the anycast deployment (the site reached is implied by the path's
endpoint). A fraction **ρ** of groups host probes.

**Measurements.** A budget `B` is spent one measurement at a time, each of
one of two types:

- **Task** — `traceroute(g)`: returns the true AS path `P_g`. Available only
  for probe-holding groups `g`. Answers `g` directly; every hop is also
  pooled evidence about on-path ASes' policies.
- **Audit** — `looking_glass(x)`: returns AS `x`'s chosen best route (full
  path) toward the prefix. Available at any transit AS. Pure model
  information, no probe required; reaches parts of the graph that never
  appear on probe-visible paths.

**Question.** How should `B` be divided between task and audit measurements
to minimize path-prediction error over **all** user groups (measured and
unmeasured)? Hypothesis: unlike geolocation, the optimal audit share is
**> 0**, because policy is non-poolable and probe-less regions of the graph
are unreachable by task pooling.

**Scoring** (over all user groups):

1. **Exact-path match rate** — headline metric.
2. **Mean hop-prefix overlap** — fraction of hops correct from the user side
   before first divergence (partial credit diagnostic).
3. **Site (catchment) accuracy** — derived metric: does the predicted path
   end at the true site?

**Information boundary.** True θ and true routes are locked during
inference, enforced at runtime by a `LockedRoutes` analogue of
`utils.LockedLocationDict` (access during the inference block raises).
Known to inference: the graph, relationships, site homing, the probe set,
the looking-glass set, and all observations so far. Ground truth is touched
only to (a) answer measurements and (b) score afterward.

## Components

### `as_graph.py` — world generation

Synthetic hierarchical AS topology:

- Tier-1 clique (peers), mid-tier transit ASes (providers drawn from T1/mid),
  stub ASes (1–3 providers each), plus random peering edges.
- Provider edges follow the tier hierarchy → no customer–provider cycles →
  Gao-Rexford safety (guaranteed convergence) by construction.
- Anycast deployment: `K` sites modeled as `K` distinct announcement points
  for one origin, each attached to a distinct set of upstream ASes.
- θ sampling: tie-break permutations per AS; local-pref deviations with
  probability `p_dev`.
- **Stage-2 knob (designed now, implemented later):** hidden peering links —
  some true edges unknown to inference, widening model uncertainty from
  parameters to structure.

### `bgp_sim.py` — routing simulator

Standard three-phase Gao-Rexford propagation (customer routes up, then
across peers, then down to customers). Decision order:

1. local-pref class (customer > peer > provider, with θ's deviations),
2. shortest AS path,
3. the AS's hidden tie-break ranking.

O(E) per site announcement; output = per-AS best route (site + full path).
Deterministic given (G, θ).

### `world.py` — ground truth + measurement API

`RoutingWorld` holds (G, θ, routes) and exposes exactly `traceroute(g)`
(validates `g` is in the probe set) and `looking_glass(x)` (validates `x`
is in the LG set). Wraps θ and routes in `LockedRoutes`; locked during
inference, unlocked for scoring.

### `ensemble_estimator.py` — inference

**Ensemble of worlds, filtering-first:**

- Sample `M` policy vectors θ₁…θ_M from the prior **once per trial** and
  precompute each world's full routing solution.
- An observation filters: kill every world whose precomputed routes
  disagree with it. No re-simulation during a run — updates are free.
- Prediction: weighted-majority path per group. Uncertainty: ensemble
  disagreement (1 − majority weight) per group; total uncertainty = mean
  disagreement over groups.
- Per-AS policy marginals are derivable from the surviving ensemble (used
  for diagnostics and audit-site selection heuristics).
- **Degeneracy handling (v1):** large `M`, and if all worlds are killed,
  fall back to partial-consistency weighting (worlds ranked by number of
  observations matched). MCMC-style regeneration of θ conditioned on
  observations is a documented follow-up, only if effective sample size
  collapses in practice.
- Hidden-links stage 2 slots in by widening the sampling space; the
  estimator itself is unchanged.

### `strategies.py` — baselines and selection

Selection × estimation grid, mirroring `Geolocator_Comparator`:

| Selection | Estimator | Role |
|---|---|---|
| random task-only (α = 0) | path-copy | dumb baseline (NN analogue) |
| random task-only (α = 0) | ensemble | model value without audits |
| fixed audit share α ∈ {0, 0.1, …, 0.5} | ensemble | **headline sweep** |
| greedy (expected disagreement reduction) | ensemble | later experiment |
| oracle (min true error; cheats) | ensemble | upper bound |

- **Path-copy baseline:** an unmeasured group copies the observed path of
  the "nearest" measured group — same provider first, then shortest graph
  distance — prepending its own first hop(s). The dumb-but-strong analogue
  of nearest-neighbor.
- **Fixed-α:** ⌈αB⌉ looking-glass queries (site chosen at random among
  transit ASes; a high-betweenness variant as a cheap heuristic arm),
  remainder random traceroutes among probe groups.
- **Greedy:** for each candidate measurement, the outcome under each
  surviving world is already precomputed, so the candidate partitions the
  ensemble; expected posterior disagreement is computable exactly. Pick the
  candidate minimizing it. (This is the routing analogue of the
  `info_gain` support-set utility, but exact and cheap.)
- **Oracle:** picks the measurement that minimizes true scored error;
  explicitly violates the boundary — that is its job.

### Experiments

Each experiment runs ≥ 30 seeds and reports means with 95% CIs — single-run
results were misleading noise in the geolocation study and are not accepted
here either.

1. **`experiment_audit_vs_task_routing.py`** — headline. Error vs. budget
   for α ∈ {0 … 0.5}, at ρ ∈ {0.1, 0.3}. Output:
   `figures/route_bed/audit_vs_task_routing.pdf`. The question: is the
   budget-optimal α > 0?
2. **`experiment_coverage_sweep.py`** — how the optimal α moves as probe
   coverage ρ sweeps 0.05 → 1.0 (the far-targets analogue: audits should
   pay most where task measurements cannot reach).
3. **`experiment_greedy_selection.py`** — greedy vs. random vs. oracle at
   the best fixed α (and greedy free to choose measurement type itself).

Figure convention: scripts write to `figures/route_bed/` (gitignored raw
output); curated copies committed to `route_bed/plots/`; findings narrative
in `route_bed/RESULTS.md`; how-to in `route_bed/README.md`.

### Default parameters

| Knob | Default |
|---|---|
| ASes | ~1000 (~700 stubs = user groups) |
| Sites K | 8 |
| Ensemble size M | ~2000 |
| Budget B | sweep up to a few hundred |
| Probe coverage ρ | {0.1, 0.3} (swept in exp 2) |
| Local-pref deviation `p_dev` | ~0.15 (knob) |
| Seeds | ≥ 30 |

Cost sanity: one trial = M route propagations at O(K·E) each, precomputed
once; observation updates are filtering only. Well within laptop budget.

## Tests (`route_bed/tests/`)

- **Simulator:** hand-computed routes on small fixture graphs; Gao-Rexford
  valley-free invariant checked on every emitted path; convergence.
- **Boundary:** touching θ or true routes during inference raises.
- **Estimator sanity:** observed groups are predicted exactly after their
  traceroute; total disagreement is non-increasing in observations;
  filtering with the true world always leaves the true world alive.
- **E2E (small graph, few seeds):** ensemble beats path-copy at low ρ;
  oracle ≥ every honest strategy; α > 0 beats α = 0 in a world built so
  audit information is binding (mechanism demo — the analogue of
  `experiment_audit_vs_task.py`'s synthetic win).

## Out of scope (v1)

- Hidden links / structural uncertainty (stage 2; the generator carries the
  knob from day one, the estimator handles it later).
- Real data (RIPE Atlas traceroutes, RIS/RouteViews collectors) — the
  measurement API (`traceroute`/`looking_glass`) is deliberately shaped so
  real observations can replace simulated ones.
- Intra-AS / router-level detail, latency, load. Paths are AS-level only.
- MCMC ensemble regeneration (documented follow-up on ESS collapse).
