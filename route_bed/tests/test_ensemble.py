import numpy as np
import pytest

from route_bed.bgp_sim import run_bgp
from route_bed.world import inference_mode
from route_bed.tests.fixtures import make_setup


def test_true_world_never_filtered():
    # splice the TRUE solution into the ensemble: no stream of honest
    # observations can ever kill it
    g, sites, world, est = make_setup()
    est.worlds = est.worlds + [run_bgp(g, sites, world.policy)]
    est._reset()
    with inference_mode(world):
        for x in world.probe_groups[:10]:
            est.observe(x, world.traceroute(x))
        for x in world.lg_ases[:10]:
            est.observe(x, world.looking_glass(x))
    assert est.alive[-1]


def test_observed_group_predicted_exactly():
    g, sites, world, est = make_setup()
    g0 = world.probe_groups[0]
    with inference_mode(world):
        path = world.traceroute(g0)
        est.observe(g0, path)
        site, pred, weight = est.predict(g0)
    assert pred == path and weight == 1.0
    assert site == world.true_site(g0)


def test_degenerate_fallback_still_predicts():
    g, sites, world, est = make_setup(m=20)
    fake = (999999,)   # impossible path kills every world
    est.observe(g.stubs[0], fake)
    assert not est.alive.any()
    w = est.weights()
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    site, path, weight = est.predict(g.stubs[1])
    assert isinstance(path, tuple) and 0 < weight <= 1.0


def test_uncertainty_decreases_on_average():
    drops = []
    for seed in range(5):
        g, sites, world, est = make_setup(seed=seed, m=60)
        groups = g.stubs
        before = est.total_uncertainty(groups)
        with inference_mode(world):
            for x in world.probe_groups[:8]:
                est.observe(x, world.traceroute(x))
        drops.append(before - est.total_uncertainty(groups))
    assert np.mean(drops) > 0


def test_fork_shares_worlds_but_not_state():
    g, sites, world, est = make_setup(m=30)
    f = est.fork()
    assert f.worlds is est.worlds
    assert f.upstream_site == est.upstream_site
    est.observe(g.stubs[0], (999999,))
    assert not est.alive.any() and f.alive.all()


def test_fork_state_preserves_filtering():
    g, sites, world, est = make_setup(m=30)
    with inference_mode(world):
        g0 = world.probe_groups[0]
        est.observe(g0, world.traceroute(g0))
    f = est.fork_state()
    assert (f.alive == est.alive).all()
    assert f.observed == est.observed
    # further filtering on the fork does not touch the original
    f.observe(g.stubs[0], (999999,))
    assert est.alive.sum() >= f.alive.sum()


def test_prediction_deterministic():
    g, sites, world, est = make_setup(m=40)
    groups = g.stubs[:20]
    p1 = est.predict_all(groups)
    p2 = est.predict_all(groups)
    assert p1 == p2
