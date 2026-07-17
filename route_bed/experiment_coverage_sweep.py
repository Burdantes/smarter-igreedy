"""Where does the audit optimum move as probe coverage thins? (The
routing analogue of the far-targets regime finding.) Fixed budget,
sweep rho x alpha, plot error-vs-alpha per rho and optimal alpha vs rho.

Run:  python route_bed/experiment_coverage_sweep.py [--quick]"""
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
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--n-ases', type=int, default=1000)
    ap.add_argument('--m-worlds', type=int, default=2000)
    ap.add_argument('--budget', type=int, default=150)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    rhos = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
    if args.quick:
        args.seeds, args.n_ases, args.m_worlds, args.budget = 3, 150, 200, 50
        rhos = (0.05, 0.2, 0.5)

    os.makedirs(FIG_DIR, exist_ok=True)
    per_rho = {}
    for rho in rhos:
        cfgs = [TrialConfig(n_ases=args.n_ases, m_worlds=args.m_worlds,
                            budget=args.budget, probe_frac=rho,
                            alphas=ALPHAS, seed=s)
                for s in range(args.seeds)]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            per_rho[rho] = aggregate(list(ex.map(run_trial, cfgs)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    opt = {}
    for rho in rhos:
        agg = per_rho[rho]
        final = max(sorted(agg['ensemble_a0.0']))
        means = [agg[f'ensemble_a{a:.1f}'][final]['exact'][0]
                 for a in ALPHAS]
        cis = [agg[f'ensemble_a{a:.1f}'][final]['exact'][1]
               for a in ALPHAS]
        ax1.errorbar(ALPHAS, means, yerr=cis, marker='o', capsize=2,
                     label=f'rho={rho}')
        opt[rho] = ALPHAS[means.index(max(means))]
        print(f'rho={rho}: optimal alpha={opt[rho]} '
              f'(exact {max(means):.3f} vs a=0 {means[0]:.3f})')
    ax1.set_xlabel('audit share alpha')
    ax1.set_ylabel(f'exact-path match @ b={args.budget}')
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)

    ax2.plot(list(opt), [opt[r] for r in opt], marker='s', color='C3')
    ax2.set_xlabel('probe coverage rho')
    ax2.set_ylabel('budget-optimal audit share')
    ax2.set_ylim(-0.02, 0.52)
    ax2.grid(alpha=0.3)
    fig.suptitle(f'Audit optimum vs probe coverage ({args.seeds} seeds)')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'coverage_sweep.{ext}'), dpi=150)
    print(f'wrote {FIG_DIR}/coverage_sweep.pdf/.png')


if __name__ == '__main__':
    main()
