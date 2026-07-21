"""Shared multi-seed trial machinery for the route_bed experiments."""
from dataclasses import dataclass

import numpy as np

from route_bed.as_graph import generate_as_graph, place_anycast_sites
from route_bed.ensemble_estimator import EnsembleEstimator
from route_bed.scoring import score_predictions
from route_bed.world import build_world, inference_mode
from route_bed import strategies


@dataclass
class TrialConfig:
    n_ases: int = 1000
    n_tier1: int = 8
    frac_mid: float = 0.25
    k_sites: int = 8
    p_dev: float = 0.15
    probe_frac: float = 0.1
    audit_probe_frac: float = 1.0
    m_worlds: int = 2000
    budget: int = 200
    eval_every: int = 25
    alphas: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    seed: int = 0


ZERO_SCORE = {'exact': 0.0, 'overlap': 0.0, 'site': 0.0}


def upstream_site_map(sites):
    return {int(u): s for s, ups in enumerate(sites) for u in ups}


def fill_scores(snapshots, eval_points, world, groups):
    """Score each snapshot; carry the last score forward so every strategy
    reports at every eval point even when its measurement pool ran dry
    before the budget did."""
    scored = {b: score_predictions(p, world, groups)
              for b, p in snapshots.items()}
    filled, last = {}, dict(ZERO_SCORE)
    for b in sorted(set(eval_points) | set(scored)):
        if b in scored:
            last = scored[b]
        if b in eval_points:
            filled[b] = last
    return filled


def run_trial(cfg):
    """One seed of the fixed-alpha sweep (+ the path-copy baseline riding
    the alpha=0 schedule). The expensive ensemble precompute happens once
    and is shared across alphas via fork()."""
    rng = np.random.default_rng(cfg.seed)
    graph = generate_as_graph(cfg.n_ases, cfg.n_tier1, cfg.frac_mid,
                              rng=rng)
    sites = place_anycast_sites(graph, cfg.k_sites, rng)
    world = build_world(graph, sites, cfg.p_dev, cfg.probe_frac, rng,
                        audit_probe_frac=cfg.audit_probe_frac)
    groups = graph.stubs
    eval_points = list(range(cfg.eval_every, cfg.budget + 1,
                             cfg.eval_every))
    usm = upstream_site_map(sites)
    base = EnsembleEstimator(graph, sites, cfg.p_dev, cfg.m_worlds, rng)

    results = {}
    for alpha in cfg.alphas:
        srng = np.random.default_rng((cfg.seed, int(round(alpha * 100))))
        schedule = strategies.fixed_alpha_schedule(
            world.task_probes, world.audit_probes, cfg.budget, alpha, srng)
        snaps = strategies.run_schedule(world, base.fork(), schedule,
                                        eval_points, groups)
        results[f'ensemble_a{alpha:.1f}'] = fill_scores(
            snaps, eval_points, world, groups)
        if alpha == 0.0:
            results['path_copy'] = _path_copy_run(
                world, graph, usm, schedule, eval_points, groups)
    return results


def _path_copy_run(world, graph, usm, schedule, eval_points, groups):
    observed, snaps = {}, {}
    eval_set = set(eval_points)
    with inference_mode(world):
        for i, (kind, x) in enumerate(schedule, start=1):
            observed[x] = world.measure(x)  # alpha=0: task probes only
            if i in eval_set or i == len(schedule):
                snaps[i] = strategies.path_copy_predict(
                    graph, usm, dict(observed), groups)
    return fill_scores(snaps, eval_points, world, groups)


def aggregate(per_seed_results):
    """[{label: {budget: metrics}}] ->
    {label: {budget: {metric: (mean, ci95)}}}"""
    out = {}
    for label in per_seed_results[0]:
        out[label] = {}
        for b in per_seed_results[0][label]:
            out[label][b] = {}
            for m in ('exact', 'overlap', 'site'):
                vals = np.array([r[label][b][m] for r in per_seed_results])
                mean = float(vals.mean())
                ci = (float(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
                      if len(vals) > 1 else 0.0)
                out[label][b][m] = (mean, ci)
    return out
