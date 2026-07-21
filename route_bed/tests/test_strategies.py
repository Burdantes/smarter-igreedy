import numpy as np

from route_bed.as_graph import PEER, PROVIDER
from route_bed.strategies import (fixed_alpha_schedule, path_copy_predict,
                                  run_schedule)
from route_bed.tests.fixtures import build_graph, make_setup


def test_fixed_alpha_counts_and_pools():
    rng = np.random.default_rng(0)
    sched = fixed_alpha_schedule(list(range(100)), list(range(200, 260)),
                                 budget=50, alpha=0.3, rng=rng)
    kinds = [k for k, _ in sched]
    assert len(sched) == 50
    assert kinds.count('audit') == 15 and kinds.count('task') == 35
    audit_ids = [x for k, x in sched if k == 'audit']
    task_ids = [x for k, x in sched if k == 'task']
    assert len(set(audit_ids)) == 15 and all(200 <= x < 260
                                             for x in audit_ids)
    assert len(set(task_ids)) == 35 and all(0 <= x < 100 for x in task_ids)


def test_fixed_alpha_caps_at_pool_sizes():
    rng = np.random.default_rng(0)
    sched = fixed_alpha_schedule([1, 2, 3], [10, 11], budget=50, alpha=0.5,
                                 rng=rng)
    assert len(sched) == 5  # 2 audits + 3 tasks is all there is


def test_fixed_alpha_zero_means_no_audits():
    rng = np.random.default_rng(1)
    sched = fixed_alpha_schedule(list(range(30)), list(range(50, 60)),
                                 budget=10, alpha=0.0, rng=rng)
    assert all(k == 'task' for k, _ in sched) and len(sched) == 10


def test_fixed_alpha_degree_mode_picks_hubs():
    # lg pool {10: degree 3, 11: degree 1} via a star around 10
    g = build_graph(5, [1, 2, 2, 3, 3],
                    [(1, 0, PROVIDER), (2, 0, PROVIDER),
                     (3, 1, PROVIDER), (4, 1, PROVIDER)])
    # degrees: 1 has neighbors {0, 3, 4} = 3; 2 has {0} = 1
    rng = np.random.default_rng(2)
    sched = fixed_alpha_schedule([3, 4], [1, 2], budget=3, alpha=1 / 3,
                                 rng=rng, audit_mode='degree', graph=g)
    audit_ids = [x for k, x in sched if k == 'audit']
    assert audit_ids == [1]


def test_run_schedule_snapshots_at_eval_points_and_end():
    g, sites, world, est = make_setup(seed=3)
    rng = np.random.default_rng(3)
    sched = fixed_alpha_schedule(world.task_probes, world.audit_probes,
                                 budget=12, alpha=0.25, rng=rng)
    assert len(sched) == 12
    snaps = run_schedule(world, est, sched, [5, 10, 999], g.stubs[:15])
    assert set(snaps) == {5, 10, 12}
    for preds in snaps.values():
        assert set(preds) == set(g.stubs[:15])
    assert world.task_count + world.audit_count == 12


def test_path_copy_shared_provider_and_bfs():
    #   0 -- 1 (T1 peers); 2 -> 0, 3 -> 1 (mid)
    #   stubs: 4 -> {2}, 5 -> {2, 3}, 6 -> {3}
    g = build_graph(7, [1, 1, 2, 2, 3, 3, 3],
                    [(0, 1, PEER), (2, 0, PROVIDER), (3, 1, PROVIDER),
                     (4, 2, PROVIDER), (5, 2, PROVIDER), (5, 3, PROVIDER),
                     (6, 3, PROVIDER)])
    usm = {3: 0}   # site 0 homed at AS 3
    observed = {5: (5, 3)}
    preds = path_copy_predict(g, usm, observed, groups=[4, 5, 6])
    assert preds[5] == (0, (5, 3))     # measured: kept verbatim
    assert preds[4] == (0, (4, 3))     # shares provider 2 with 5 -> copy
    assert preds[6] == (0, (6, 3))     # shares provider 3 with 5 -> copy


def test_path_copy_without_measurements_returns_none():
    g, sites, world, est = make_setup(seed=4)
    preds = path_copy_predict(g, {}, {}, groups=g.stubs[:5])
    assert all(p is None for p in preds.values())
