import numpy as np

from route_bed.bgp_sim import RoutingSolution
from route_bed.ensemble_estimator import EnsembleEstimator
from route_bed.strategies import greedy_pick, oracle_pick, run_adaptive
from route_bed.tests.fixtures import make_setup


def make_manual_estimator(solutions):
    est = object.__new__(EnsembleEstimator)
    est.worlds = list(solutions)
    est.upstream_site = {}
    est._reset()
    return est


def two_world_setup():
    # 6 ASes. Terminals 0 (site 0) and 1 (site 1). AS 2 routes to 0 in
    # world A and to 1 in world B; groups 3 and 4 hang off 2, so they
    # flip with it. AS 5 routes to 1 in BOTH worlds.
    sol_a = RoutingSolution(
        np.array([-1, -1, 0, 2, 2, 1], dtype=np.int32),
        np.array([0, 1, 0, 0, 0, 1], dtype=np.int16))
    sol_b = RoutingSolution(
        np.array([-1, -1, 1, 2, 2, 1], dtype=np.int32),
        np.array([0, 1, 1, 1, 1, 1], dtype=np.int16))
    return sol_a, sol_b


def test_greedy_prefers_discriminating_measurement():
    sol_a, sol_b = two_world_setup()
    est = make_manual_estimator([sol_a, sol_b])
    # auditing AS 2 splits the two worlds (expected disagreement 0);
    # auditing AS 5 reveals nothing (disagreement stays 0.5)
    pick = greedy_pick(est, task_cands=[], audit_cands=[2, 5],
                       groups_sample=[3, 4], rng=np.random.default_rng(0))
    assert pick == ('audit', 2)


def test_greedy_degenerate_falls_back_to_random():
    sol_a, sol_b = two_world_setup()
    est = make_manual_estimator([sol_a, sol_b])
    est.alive[:] = False
    pick = greedy_pick(est, task_cands=[3], audit_cands=[2],
                       groups_sample=[3, 4], rng=np.random.default_rng(0))
    assert pick in (('task', 3), ('audit', 2))


def test_oracle_pick_returns_valid_candidate():
    g, sites, world, est = make_setup(seed=5, m=40)
    rng = np.random.default_rng(5)
    sample = g.stubs[:20]
    pick = oracle_pick(world, est, world.task_probes[:5],
                       world.audit_probes[:5], sample, rng, n_cands=6)
    kind, x = pick
    assert (kind == 'task' and x in world.task_probes[:5]) or \
           (kind == 'audit' and x in world.audit_probes[:5])


def test_run_adaptive_greedy_smoke():
    g, sites, world, est = make_setup(seed=6, m=40)
    rng = np.random.default_rng(6)
    snaps = run_adaptive(world, est, budget=10, eval_points=[5, 10],
                         groups=g.stubs, picker=greedy_pick, rng=rng)
    assert set(snaps) == {5, 10}
    assert world.task_count + world.audit_count == 10
    for preds in snaps.values():
        assert set(preds) == set(g.stubs)


def test_run_adaptive_never_repeats_a_measurement():
    g, sites, world, est = make_setup(seed=7, m=30)
    rng = np.random.default_rng(7)
    seen = []
    orig_observe = est.observe

    def spy(as_id, path):
        seen.append(as_id)
        return orig_observe(as_id, path)

    est.observe = spy
    run_adaptive(world, est, budget=15, eval_points=[15], groups=g.stubs,
                 picker=greedy_pick, rng=rng)
    assert len(seen) == len(set(seen)) == 15


def test_run_adaptive_oracle_unlocked_smoke():
    g, sites, world, est = make_setup(seed=8, m=40)
    rng = np.random.default_rng(8)

    def picker(e, tc, ac, gs, r):
        return oracle_pick(world, e, tc, ac, gs, r, n_cands=6)

    snaps = run_adaptive(world, est, budget=6, eval_points=[6],
                         groups=g.stubs, picker=picker, rng=rng,
                         locked=False)
    assert 6 in snaps


def test_run_adaptive_stops_when_pools_run_dry():
    g, sites, world, est = make_setup(seed=9, m=30, probe_frac=0.05)
    world.audit_probes = world.audit_probes[:2]
    world._audit_set = set(world.audit_probes)
    n_pool = len(world.task_probes) + 2
    rng = np.random.default_rng(9)
    snaps = run_adaptive(world, est, budget=n_pool + 50,
                         eval_points=[n_pool + 50], groups=g.stubs,
                         picker=greedy_pick, rng=rng)
    assert world.task_count + world.audit_count == n_pool
    assert max(snaps) == n_pool   # final snapshot at the last real step
