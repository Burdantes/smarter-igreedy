"""Greedy vs random vs oracle selection (greedy chooses measurement TYPE
freely). Smaller world: greedy/oracle are per-step expensive.

Run:  python route_bed/experiment_greedy_selection.py [--quick]"""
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
import numpy as np

from route_bed.as_graph import generate_as_graph, place_anycast_sites
from route_bed.ensemble_estimator import EnsembleEstimator
from route_bed.harness import TrialConfig, aggregate, fill_scores
from route_bed import strategies
from route_bed.world import build_world

FIG_DIR = os.path.join('figures', 'route_bed')


def run_one_seed(cfg):
    rng = np.random.default_rng(cfg.seed)
    graph = generate_as_graph(cfg.n_ases, cfg.n_tier1, cfg.frac_mid,
                              rng=rng)
    sites = place_anycast_sites(graph, cfg.k_sites, rng)
    world = build_world(graph, sites, cfg.p_dev, cfg.probe_frac, rng)
    groups = graph.stubs
    eval_points = list(range(cfg.eval_every, cfg.budget + 1,
                             cfg.eval_every))
    base = EnsembleEstimator(graph, sites, cfg.p_dev, cfg.m_worlds, rng)
    out = {}

    for alpha in (0.0, 0.2):
        srng = np.random.default_rng((cfg.seed, int(alpha * 100)))
        sched = strategies.fixed_alpha_schedule(
            world.task_probes, world.audit_probes, cfg.budget, alpha, srng)
        snaps = strategies.run_schedule(world, base.fork(), sched,
                                        eval_points, groups)
        out[f'random_a{alpha:.1f}'] = fill_scores(snaps, eval_points,
                                                  world, groups)

    grng = np.random.default_rng((cfg.seed, 7))
    snaps = strategies.run_adaptive(world, base.fork(), cfg.budget,
                                    eval_points, groups,
                                    strategies.greedy_pick, grng)
    out['greedy'] = fill_scores(snaps, eval_points, world, groups)

    orng = np.random.default_rng((cfg.seed, 11))

    def picker(e, tc, ac, gs, r):
        return strategies.oracle_pick(world, e, tc, ac, gs, r)

    snaps = strategies.run_adaptive(world, base.fork(), cfg.budget,
                                    eval_points, groups, picker, orng,
                                    locked=False)
    out['oracle'] = fill_scores(snaps, eval_points, world, groups)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=15)
    ap.add_argument('--n-ases', type=int, default=300)
    ap.add_argument('--m-worlds', type=int, default=800)
    ap.add_argument('--budget', type=int, default=120)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.n_ases, args.m_worlds, args.budget = 3, 120, 150, 30

    os.makedirs(FIG_DIR, exist_ok=True)
    cfgs = [TrialConfig(n_ases=args.n_ases, n_tier1=6, k_sites=5,
                        m_worlds=args.m_worlds, budget=args.budget,
                        eval_every=max(args.budget // 8, 5),
                        probe_frac=0.15, seed=s)
            for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        agg = aggregate(list(ex.map(run_one_seed, cfgs)))

    styles = {'random_a0.0': dict(color='0.5', linestyle='--'),
              'random_a0.2': dict(color='0.2', linestyle='--'),
              'greedy': dict(color='C0'),
              'oracle': dict(color='C3')}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, st in styles.items():
        budgets = sorted(agg[label])
        means = [agg[label][b]['exact'][0] for b in budgets]
        cis = [agg[label][b]['exact'][1] for b in budgets]
        ax.errorbar(budgets, means, yerr=cis, label=label, capsize=2, **st)
    final = max(sorted(agg['greedy']))
    for label in styles:
        print(f'{label} @ b={final}: '
              f'exact={agg[label][final]["exact"][0]:.3f}'
              f'+-{agg[label][final]["exact"][1]:.3f}')
    ax.set_xlabel('budget (measurements)')
    ax.set_ylabel('exact-path match rate (all user groups)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f'Selection strategies ({args.seeds} seeds, 95% CI)')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'greedy_selection.{ext}'),
                    dpi=150)
    print(f'wrote {FIG_DIR}/greedy_selection.pdf/.png')


if __name__ == '__main__':
    main()
