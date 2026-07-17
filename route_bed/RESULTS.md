# route_bed results

**Status: PRELIMINARY — quick-mode smoke runs only (3 seeds, tiny
worlds). No finding below is evidence until the full ≥30-seed runs
replace these numbers. Kept so the plumbing's output shape is on
record.**

## Quick-run outputs (--quick, 3 seeds)

- audit_vs_task_routing: rho=0.1 best alpha = ensemble_a0.3,
  exact 0.803+-0.022 vs alpha=0 0.749, path_copy 0.219;
  rho=0.3 best alpha = ensemble_a0.0, exact 0.803+-0.045 vs alpha=0 0.803, path_copy 0.508
- coverage_sweep: optimal alpha per rho = rho=0.05: 0.3 (exact 0.778 vs a=0 0.759); rho=0.2: 0.2 (exact 0.794 vs a=0 0.768); rho=0.5: 0.0 (exact 0.870 vs a=0 0.870)
- greedy_selection @ final budget (b=30): oracle 0.873+-0.021, greedy 0.869+-0.023,
  random_a0.2 0.877+-0.008, random_a0.0 0.865+-0.021

## Pending full runs

1. `python route_bed/experiment_audit_vs_task_routing.py` (30 seeds)
2. `python route_bed/experiment_coverage_sweep.py` (30 seeds)
3. `python route_bed/experiment_greedy_selection.py` (15 seeds)

After each: copy the figure to `route_bed/plots/` and replace the
numbers above with the full-run values + CIs. The claim under test:
**optimal audit share > 0, growing as probe coverage rho shrinks**
(recursive_bed/STUDY.md's routing prediction).
