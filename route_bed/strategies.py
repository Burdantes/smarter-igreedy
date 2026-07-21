"""Selection strategies and schedule runners. Strategies only decide WHAT
to measure; estimation lives in EnsembleEstimator / path_copy_predict —
mirroring the selection/estimation split of the geolocation comparator."""
import collections
import contextlib

import numpy as np

from route_bed.world import inference_mode


def fixed_alpha_schedule(task_probes, audit_probes, budget, alpha, rng,
                         audit_mode='random', graph=None):
    """round(alpha*budget) audit measurements (from transit probes) + the
    rest task measurements (from user-group probes), shuffled together.
    Both use the same device (world.measure); the split is over WHICH probe
    the reading comes from. Sampling is without replacement and capped at
    pool sizes, so the schedule may be shorter than the budget — running dry
    IS the scarcity the study is about.

    audit_mode='degree' (requires graph): take the highest-degree transit
    probes instead of random ones."""
    n_audit = min(int(round(alpha * budget)), len(audit_probes))
    n_task = min(budget - n_audit, len(task_probes))
    if audit_mode == 'degree':
        if graph is None:
            raise ValueError("audit_mode='degree' requires graph=")
        ranked = sorted(audit_probes, key=lambda x: (-len(graph.rel[x]), x))
        audit_ids = ranked[:n_audit]
    else:
        audit_ids = [int(x) for x in
                     rng.choice(audit_probes, size=n_audit, replace=False)]
    task_ids = [int(g) for g in
                rng.choice(task_probes, size=n_task, replace=False)]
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
            obs = world.measure(x)  # one device; kind only tags the pool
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


def _sample_cands(task_cands, audit_cands, rng, n_cands):
    cands = ([('task', g) for g in task_cands]
             + [('audit', x) for x in audit_cands])
    if len(cands) > n_cands:
        idx = rng.choice(len(cands), size=n_cands, replace=False)
        cands = [cands[i] for i in idx]
    return cands


def greedy_pick(estimator, task_cands, audit_cands, groups_sample, rng,
                n_cands=40):
    """Minimize expected posterior disagreement. Each candidate's outcome
    under each surviving world partitions the ensemble, so the expectation
    is exact (this is the routing analogue of the info_gain support-set
    utility, but computed from precomputed worlds — no simulation)."""
    cands = _sample_cands(task_cands, audit_cands, rng, n_cands)
    alive_idx = np.nonzero(estimator.alive)[0]
    if len(alive_idx) == 0:
        return cands[int(rng.integers(len(cands)))]
    sols = [estimator.worlds[i] for i in alive_idx]
    group_paths = {g: [s.path(g) for s in sols] for g in groups_sample}

    def subset_disagreement(indices):
        total = 0.0
        for g in groups_sample:
            counts = collections.Counter(group_paths[g][i] for i in indices)
            total += 1.0 - max(counts.values()) / len(indices)
        return total / len(groups_sample)

    best, best_score = None, None
    for kind, a in cands:
        outcome = collections.defaultdict(list)
        for i, s in enumerate(sols):
            outcome[s.path(a)].append(i)
        exp = sum(len(ix) / len(sols) * subset_disagreement(ix)
                  for ix in outcome.values())
        if best_score is None or exp < best_score:
            best, best_score = (kind, a), exp
    return best


def oracle_pick(world, estimator, task_cands, audit_cands, groups_sample,
                rng, n_cands=40):
    """CHEATS (by design, like Perfect_Geolocator): scores each candidate
    by the TRUE exact-match rate after observing its TRUE outcome. Must
    run with the world unlocked."""
    cands = _sample_cands(task_cands, audit_cands, rng, n_cands)
    truth = {g: world.true_path(g) for g in groups_sample}
    best, best_exact = None, -1.0
    for kind, a in cands:
        fork = estimator.fork_state()
        fork.observe(a, world.true_path(a))
        preds = fork.predict_all(groups_sample)
        exact = float(np.mean([preds[g][1] == truth[g]
                               for g in groups_sample]))
        if exact > best_exact:
            best, best_exact = (kind, a), exact
    return best


def run_adaptive(world, estimator, budget, eval_points, groups, picker,
                 rng, group_sample_size=60, locked=True):
    """Adaptive selection loop. picker(estimator, task_cands, audit_cands,
    groups_sample, rng) -> (kind, id). Each candidate is used at most
    once. locked=False is for the oracle picker only (the sanctioned
    cheat)."""
    task_cands = set(world.task_probes)
    audit_cands = set(world.audit_probes)
    snapshots = {}
    eval_set = set(eval_points)
    ctx = inference_mode(world) if locked else contextlib.nullcontext()
    last = 0
    with ctx:
        for i in range(1, budget + 1):
            if not task_cands and not audit_cands:
                break
            sample = [int(g) for g in rng.choice(
                groups, size=min(group_sample_size, len(groups)),
                replace=False)]
            kind, x = picker(estimator, sorted(task_cands),
                             sorted(audit_cands), sample, rng)
            if kind == 'task':
                task_cands.discard(x)
            else:
                audit_cands.discard(x)
            estimator.observe(x, world.measure(x))
            last = i
            if i in eval_set:
                snapshots[i] = estimator.predict_all(groups)
        if last and last not in snapshots:
            snapshots[last] = estimator.predict_all(groups)
    return snapshots
