"""Headline experiment: is the budget-optimal audit share > 0 for anycast
route prediction? Error vs budget for alpha in {0..0.5} at two probe
coverages, >=30 seeds with 95% CIs.

Run:  python route_bed/experiment_audit_vs_task_routing.py [--quick]
Full run is heavy (~30-60 min on 8 cores at defaults)."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from route_bed.harness import TrialConfig, aggregate, run_trial

FIG_DIR = os.path.join('figures', 'route_bed')


def style(label):
    if label == 'path_copy':
        return dict(color='0.3', linestyle='--')
    alpha = float(label.split('_a')[1])
    cmap = plt.get_cmap('viridis')
    return dict(color=cmap(alpha / 0.5 * 0.85))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--n-ases', type=int, default=1000)
    ap.add_argument('--m-worlds', type=int, default=2000)
    ap.add_argument('--budget', type=int, default=200)
    ap.add_argument('--audit-probe-frac', type=float, default=1.0,
                    help='fraction of transit ASes hosting an audit probe '
                         '(1.0 = a probe at every transit; <1 = a realistic '
                         'limited transit fleet)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--quick', action='store_true', help='tiny smoke run')
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.n_ases, args.m_worlds, args.budget = 3, 150, 200, 60

    os.makedirs(FIG_DIR, exist_ok=True)
    rhos = (0.1, 0.3)
    fig, axes = plt.subplots(1, len(rhos), figsize=(11, 4), sharey=True)
    for ax, rho in zip(axes, rhos):
        cfgs = [TrialConfig(n_ases=args.n_ases, m_worlds=args.m_worlds,
                            budget=args.budget, probe_frac=rho,
                            audit_probe_frac=args.audit_probe_frac, seed=s)
                for s in range(args.seeds)]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            per_seed = list(ex.map(run_trial, cfgs))
        agg = aggregate(per_seed)
        for label in sorted(agg):
            budgets = sorted(agg[label])
            means = [agg[label][b]['exact'][0] for b in budgets]
            cis = [agg[label][b]['exact'][1] for b in budgets]
            ax.errorbar(budgets, means, yerr=cis, label=label, capsize=2,
                        **style(label))
        ax.set_title(f'probe coverage rho={rho}')
        ax.set_xlabel('budget (measurements)')
        ax.grid(alpha=0.3)

        final = max(sorted(agg['ensemble_a0.0']))
        ens = [l for l in agg if l.startswith('ensemble')]
        best = max(ens, key=lambda l: agg[l][final]['exact'][0])
        print(f'rho={rho} @ b={final}: best={best} '
              f'exact={agg[best][final]["exact"][0]:.3f}'
              f'+-{agg[best][final]["exact"][1]:.3f} | '
              f'a0.0={agg["ensemble_a0.0"][final]["exact"][0]:.3f} | '
              f'path_copy={agg["path_copy"][final]["exact"][0]:.3f}')
    axes[0].set_ylabel('exact-path match rate (all user groups)')
    axes[0].legend(fontsize=7)
    fig.suptitle('Task vs audit: anycast route prediction '
                 f'({args.seeds} seeds, 95% CI; '
                 f'audit_probe_frac={args.audit_probe_frac})')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'audit_vs_task_routing.{ext}'),
                    dpi=150)
    print(f'wrote {FIG_DIR}/audit_vs_task_routing.pdf/.png')


if __name__ == '__main__':
    main()
