"""End-to-end pins on small worlds. These are statistical claims over a
few seeds — margins are deliberately loose; the real numbers come from
the 30-seed experiments."""
import numpy as np

from route_bed.as_graph import generate_as_graph, place_anycast_sites
from route_bed.ensemble_estimator import EnsembleEstimator
from route_bed.harness import (TrialConfig, aggregate, fill_scores,
                               run_trial)
from route_bed import strategies
from route_bed.world import build_world

QUICK = dict(n_ases=120, n_tier1=4, frac_mid=0.3, k_sites=3, m_worlds=250,
             budget=40, eval_every=10)


def test_all_metrics_present_bounded_and_aggregable():
    cfg = TrialConfig(**QUICK, probe_frac=0.2, alphas=(0.0, 0.3), seed=0)
    r = run_trial(cfg)
    assert set(r) == {'ensemble_a0.0', 'ensemble_a0.3', 'path_copy'}
    expected_budgets = set(range(10, 41, 10))
    for label, per_b in r.items():
        assert set(per_b) == expected_budgets
        for m in per_b.values():
            assert set(m) == {'exact', 'overlap', 'site'}
            assert all(0.0 <= v <= 1.0 for v in m.values())
    agg = aggregate([r, r])
    mean, ci = agg['ensemble_a0.0'][40]['exact']
    assert ci == 0.0   # identical seeds -> zero spread
    assert mean == r['ensemble_a0.0'][40]['exact']


def test_ensemble_beats_path_copy_at_low_coverage():
    finals_e, finals_p = [], []
    for seed in range(4):
        cfg = TrialConfig(**QUICK, probe_frac=0.15, alphas=(0.0,),
                          seed=seed)
        r = run_trial(cfg)
        finals_e.append(r['ensemble_a0.0'][40]['exact'])
        finals_p.append(r['path_copy'][40]['exact'])
    assert np.mean(finals_e) >= np.mean(finals_p)


def test_audit_share_pays_when_task_pool_is_tiny():
    # The mechanism demo (the routing analogue of the synthetic audit win
    # in recursive_bed): probes cover ~2% of stubs so the alpha=0 schedule
    # runs dry after a couple of traceroutes, while alpha=0.5 keeps buying
    # model information at looking glasses.
    gains = []
    for seed in range(4):
        # m_worlds=1000, not QUICK's 250: ~20 audit observations filter out
        # every world in a 250-sample prior (degenerate max-match fallback),
        # which under-powers the pin. The claim holds 4/4 seeds at M=1000.
        cfg = TrialConfig(**{**QUICK, 'm_worlds': 1000}, probe_frac=0.02,
                          p_dev=0.3, alphas=(0.0, 0.5), seed=seed)
        r = run_trial(cfg)
        gains.append(r['ensemble_a0.5'][40]['exact']
                     - r['ensemble_a0.0'][40]['exact'])
    assert np.mean(gains) > 0


def test_oracle_at_least_matches_random_selection():
    diffs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        graph = generate_as_graph(120, n_tier1=4, frac_mid=0.3, rng=rng)
        sites = place_anycast_sites(graph, 3, rng)
        world = build_world(graph, sites, p_dev=0.2, probe_frac=0.15,
                            rng=rng)
        groups = graph.stubs
        base = EnsembleEstimator(graph, sites, 0.2, 200, rng)

        srng = np.random.default_rng(seed + 100)
        sched = strategies.fixed_alpha_schedule(
            world.task_probes, world.audit_probes, 12, 0.2, srng)
        r_snaps = strategies.run_schedule(world, base.fork(), sched, [12],
                                          groups)
        r_score = fill_scores(r_snaps, [12], world, groups)[12]['exact']

        orng = np.random.default_rng(seed + 200)

        def picker(e, tc, ac, gs, r):
            return strategies.oracle_pick(world, e, tc, ac, gs, r,
                                          n_cands=10)

        o_snaps = strategies.run_adaptive(world, base.fork(), 12, [12],
                                          groups, picker, orng,
                                          locked=False)
        o_score = fill_scores(o_snaps, [12], world, groups)[12]['exact']
        diffs.append(o_score - r_score)
    assert np.mean(diffs) >= -0.02   # small noise guard on 3 seeds
