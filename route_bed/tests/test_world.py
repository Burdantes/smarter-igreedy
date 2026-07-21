import numpy as np
import pytest

from route_bed.as_graph import generate_as_graph, place_anycast_sites
from route_bed.world import BoundaryError, build_world, inference_mode
from route_bed.tests.fixtures import small_world


def test_truth_locked_during_inference():
    w = small_world()
    g0 = w.task_probes[0]
    with inference_mode(w):
        with pytest.raises(BoundaryError):
            w.true_path(g0)
        with pytest.raises(BoundaryError):
            w.true_site(g0)
        with pytest.raises(BoundaryError):
            w.policy
    assert isinstance(w.true_path(g0), tuple)  # unlocked again


def test_lock_released_on_exception():
    w = small_world()
    with pytest.raises(KeyError):
        with inference_mode(w):
            raise KeyError('boom')
    assert not w.locked


def test_measure_works_while_locked_and_counts_by_role():
    # one device: measuring a user-group probe counts as a task, measuring
    # a transit probe counts as an audit.
    w = small_world()
    g0 = w.task_probes[0]
    x0 = w.audit_probes[0]
    with inference_mode(w):
        p = w.measure(g0)
        q = w.measure(x0)
    assert p == w.true_path(g0)
    assert q == w.true_path(x0)
    assert w.task_count == 1 and w.audit_count == 1


def test_measure_requires_a_probe():
    w = small_world()
    non_probe = next(s for s in w.graph.stubs
                     if s not in set(w.task_probes))
    with pytest.raises(ValueError):
        w.measure(non_probe)


def test_probe_fleet_spans_both_tiers():
    w = small_world(probe_frac=0.25)
    n_stubs = len(w.graph.stubs)
    assert len(w.task_probes) == max(1, round(0.25 * n_stubs))
    assert set(w.task_probes) <= set(w.graph.stubs)
    ups = {u for s in w.sites for u in s}
    # audit probes sit on transit ASes (never a stub, never a site upstream)
    assert all(x not in ups for x in w.audit_probes)
    assert all(w.graph.tier[x] < 3 for x in w.audit_probes)


def test_audit_probe_frac_limits_the_transit_fleet():
    # audit_probe_frac < 1 means only a sampled subset of transits host a
    # probe (a realistic limited fleet), not one at every transit.
    rng = np.random.default_rng(3)
    g = generate_as_graph(n_ases=300, n_tier1=5, frac_mid=0.25, rng=rng)
    sites = place_anycast_sites(g, k_sites=3, rng=rng)
    ups = {u for s in sites for u in s}
    n_transit = len([x for x in g.transits if x not in ups])
    w = build_world(g, sites, p_dev=0.15, probe_frac=0.2,
                    audit_probe_frac=0.1, rng=rng)
    assert len(w.audit_probes) == max(1, round(0.1 * n_transit))
    assert len(w.audit_probes) < n_transit
    assert all(g.tier[x] < 3 for x in w.audit_probes)
