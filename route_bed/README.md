# route_bed — task vs. audit measurement for anycast route prediction

The routing instantiation of the recursive-BED question studied for
geolocation in `recursive_bed/`:

> Given a limited measurement budget, should you spend it OBSERVING
> user groups' routes (task: traceroutes from probes), or PINNING the
> routing model (audit: looking-glass queries at transit ASes)?

`recursive_bed/STUDY.md` predicts routing is the domain where auditing
pays (> 0 optimal audit share), because per-AS policy is non-poolable
and probe-less regions of the AS graph never appear on measured paths.
This folder tests that prediction on a synthetic Gao-Rexford world.

Design spec: `docs/superpowers/specs/2026-07-14-route-bed-design.md`.
Findings: [`RESULTS.md`](RESULTS.md). Figures: `figures/route_bed/`
(raw, gitignored) and [`plots/`](plots/) (curated, committed).

## The setup

- **World**: synthetic AS graph (tier-1 clique / mid transit / stubs)
  with Gao-Rexford relationships (known to inference). An anycast prefix
  is announced from K sites, each homed at distinct transit upstreams.
  Unknown policy θ: per-AS neighbor tie-breaks + local-pref deviations
  (prob `p_dev`). Ground truth routing = deterministic BGP fixed point
  (`bgp_sim.py`); non-converging policies are resampled.
- **Answer**: each stub AS ("user group")'s full AS path to the
  deployment. Metrics: exact-path match (headline), hop-prefix overlap,
  site accuracy.
- **Task measurement** `traceroute(g)`: true path of probe-holding group
  g (fraction rho of stubs host probes).
- **Audit measurement** `looking_glass(x)`: transit AS x's chosen route.
- **Estimator**: ensemble of M policy worlds precomputed from the prior;
  observations filter worlds (`ensemble_estimator.py`). Baseline:
  path-copy (nearest measured group, the NN analogue).
- **Boundary**: true θ/routes locked during inference
  (`world.inference_mode`); only the two measurement channels work.

## Running

```bash
# from the repo root, project env active
python -m pytest route_bed/tests -q          # full suite

python route_bed/experiment_audit_vs_task_routing.py   # headline (~30-60 min)
python route_bed/experiment_coverage_sweep.py          # optimum vs coverage
python route_bed/experiment_greedy_selection.py        # greedy/oracle

# every script takes --quick (minutes, 3 seeds — smoke only, not evidence)
# and --seeds/--n-ases/--m-worlds/--budget/--jobs
```

## Layout

| File | What |
|---|---|
| `as_graph.py` | topology generator, anycast site placement, policy prior |
| `bgp_sim.py` | GR BGP fixed point; `is_valley_free` invariant |
| `world.py` | ground truth + measurement API + inference lock |
| `ensemble_estimator.py` | filtering ensemble + degeneracy fallback |
| `strategies.py` | fixed-alpha schedules, path-copy, greedy, oracle |
| `harness.py` | TrialConfig, run_trial, aggregation with 95% CIs |
| `scoring.py` | exact / prefix-overlap / site metrics |
| `experiment_*.py` | the three experiments |

Stage 2 (designed, not implemented): hidden peering links —
`generate_as_graph(hidden_peer_frac=...)` raises NotImplementedError.
