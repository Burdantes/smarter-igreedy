"""Device-matched audit value: does auditing still pay when the audit
'looking glass' is just a probe (same device as a task probe), so audit
vantage points are a LIMITED, sampled transit fleet rather than a free
query at every transit?

Fix sparse probe coverage (rho, where auditing paid under the old
all-transits model) and sweep audit_probe_frac — the fraction of transit
ASes that host a probe. For each fleet size, find the best audit share
alpha and its gain over task-only (alpha=0). If the gain survives as the
transit fleet shrinks toward parity with the task fleet, auditing genuinely
pays with a realistic fleet; if it decays to zero, the earlier win leaned on
the unlimited-looking-glass artifact.

Run:  python route_bed/experiment_audit_fleet.py [--quick]"""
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
    ap.add_argument('--m-worlds', type=int, default=3000)
    ap.add_argument('--budget', type=int, default=150)
    ap.add_argument('--rho', type=float, default=0.1,
                    help='probe coverage of user groups (sparse by default)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    fleets = (1.0, 0.5, 0.25, 0.1, 0.05, 0.02)
    if args.quick:
        args.seeds, args.n_ases, args.m_worlds, args.budget = 3, 150, 300, 60
        fleets = (1.0, 0.1, 0.02)

    os.makedirs(FIG_DIR, exist_ok=True)
    per_fleet = {}
    for apf in fleets:
        cfgs = [TrialConfig(n_ases=args.n_ases, m_worlds=args.m_worlds,
                            budget=args.budget, probe_frac=args.rho,
                            audit_probe_frac=apf, alphas=ALPHAS, seed=s)
                for s in range(args.seeds)]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            per_fleet[apf] = aggregate(list(ex.map(run_trial, cfgs)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    gains, gain_cis = [], []
    for apf in fleets:
        agg = per_fleet[apf]
        final = max(sorted(agg['ensemble_a0.0']))
        means = [agg[f'ensemble_a{a:.1f}'][final]['exact'][0] for a in ALPHAS]
        cis = [agg[f'ensemble_a{a:.1f}'][final]['exact'][1] for a in ALPHAS]
        ax1.errorbar(ALPHAS, means, yerr=cis, marker='o', capsize=2,
                     label=f'fleet={apf}')
        best_i = means.index(max(means))
        gains.append(means[best_i] - means[0])
        # CI of the gain (best vs a=0), added in quadrature
        gain_cis.append((cis[best_i] ** 2 + cis[0] ** 2) ** 0.5)
        print(f'audit_probe_frac={apf:<5}: best alpha={ALPHAS[best_i]} '
              f'exact={means[best_i]:.3f} vs a0={means[0]:.3f} '
              f'(gain {means[best_i]-means[0]:+.3f})')
    ax1.set_xlabel('audit share alpha')
    ax1.set_ylabel(f'exact-path match @ b={args.budget}')
    ax1.set_title(f'coverage rho={args.rho}')
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)

    ax2.errorbar([str(f) for f in fleets], gains, yerr=gain_cis,
                 marker='s', capsize=3, color='C3')
    ax2.axhline(0, color='0.5', lw=0.8)
    ax2.set_xlabel('audit probe fleet (fraction of transits)')
    ax2.set_ylabel('best audit gain over task-only')
    ax2.set_title('does auditing still pay with a limited fleet?')
    ax2.grid(alpha=0.3)
    fig.suptitle('Device-matched audit value vs transit-probe fleet size '
                 f'({args.seeds} seeds, 95% CI)')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'audit_fleet.{ext}'), dpi=150)
    print(f'wrote {FIG_DIR}/audit_fleet.pdf/.png')


if __name__ == '__main__':
    main()
