"""Selection strategies and schedule runners. Strategies only decide WHAT
to measure; estimation lives in EnsembleEstimator / path_copy_predict —
mirroring the selection/estimation split of the geolocation comparator."""
import collections
import contextlib

import numpy as np

from route_bed.world import inference_mode


def fixed_alpha_schedule(probe_groups, lg_ases, budget, alpha, rng,
                         audit_mode='random', graph=None):
    """round(alpha*budget) audit (looking-glass) measurements + the rest
    task traceroutes, shuffled together. Sampling is without replacement
    and capped at pool sizes, so the schedule may be shorter than the
    budget — running dry IS the scarcity the study is about.

    audit_mode='degree' (requires graph): take the highest-degree LG ASes
    instead of random ones."""
    n_audit = min(int(round(alpha * budget)), len(lg_ases))
    n_task = min(budget - n_audit, len(probe_groups))
    if audit_mode == 'degree':
        if graph is None:
            raise ValueError("audit_mode='degree' requires graph=")
        ranked = sorted(lg_ases, key=lambda x: (-len(graph.rel[x]), x))
        audit_ids = ranked[:n_audit]
    else:
        audit_ids = [int(x) for x in
                     rng.choice(lg_ases, size=n_audit, replace=False)]
    task_ids = [int(g) for g in
                rng.choice(probe_groups, size=n_task, replace=False)]
    schedule = ([('audit', x) for x in audit_ids]
                + [('task', g) for g in task_ids])
    rng.shuffle(schedule)
    return schedule


def run_schedule(world, estimator, schedule, eval_points, groups):
    """Feed measurements in order under the inference lock; snapshot
    predictions at eval points and at the final measurement. Scoring
    happens OUTSIDE the lock (score_predictions reads ground truth)."""
    snapshots = {}
    eval_set = set(eval_points)
    with inference_mode(world):
        for i, (kind, x) in enumerate(schedule, start=1):
            obs = (world.traceroute(x) if kind == 'task'
                   else world.looking_glass(x))
            estimator.observe(x, obs)
            if i in eval_set or i == len(schedule):
                snapshots[i] = estimator.predict_all(groups)
    return snapshots


def path_copy_predict(graph, upstream_site, observed_paths, groups):
    """Dumb baseline (the NN analogue): an unmeasured group copies the
    observed path of the nearest measured group — shared provider first,
    then undirected BFS distance — substituting itself as the first hop.
    The copied path need not exist in the graph; that is the point of a
    dumb baseline."""
    measured = {g: p for g, p in observed_paths.items()
                if graph.tier[g] == 3}
    preds = {}
    for g in groups:
        if g in observed_paths:
            path = observed_paths[g]
            preds[g] = (upstream_site.get(path[-1], -1), path)
            continue
        donor = _nearest_measured(graph, g, measured)
        if donor is None:
            preds[g] = None
            continue
        path = (g,) + measured[donor][1:]
        preds[g] = (upstream_site.get(path[-1], -1), path)
    return preds


def _nearest_measured(graph, g, measured):
    if not measured:
        return None
    g_prov = set(graph.providers(g))
    shared = [m for m in measured if g_prov & set(graph.providers(m))]
    if shared:
        return min(shared)
    seen = {g}
    frontier = [g]
    while frontier:
        nxt = []
        for u in frontier:
            for v in graph.rel[u]:
                if v in seen:
                    continue
                if v in measured:
                    return v
                seen.add(v)
                nxt.append(v)
        frontier = nxt
    return None
