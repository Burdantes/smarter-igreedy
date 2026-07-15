import pytest

from route_bed.world import BoundaryError, inference_mode
from route_bed.tests.fixtures import small_world


def test_truth_locked_during_inference():
    w = small_world()
    g0 = w.probe_groups[0]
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


def test_measurement_channels_work_while_locked_and_count():
    w = small_world()
    g0 = w.probe_groups[0]
    x0 = w.lg_ases[0]
    with inference_mode(w):
        p = w.traceroute(g0)
        q = w.looking_glass(x0)
    assert p == w.true_path(g0)
    assert q == w.true_path(x0)
    assert w.task_count == 1 and w.audit_count == 1


def test_traceroute_requires_probe():
    w = small_world()
    non_probe = next(s for s in w.graph.stubs
                     if s not in set(w.probe_groups))
    with pytest.raises(ValueError):
        w.traceroute(non_probe)


def test_looking_glass_requires_lg_as():
    w = small_world()
    with pytest.raises(ValueError):
        w.looking_glass(w.graph.stubs[0])


def test_probe_fraction_and_lg_set():
    w = small_world(probe_frac=0.25)
    n_stubs = len(w.graph.stubs)
    assert len(w.probe_groups) == max(1, round(0.25 * n_stubs))
    assert set(w.probe_groups) <= set(w.graph.stubs)
    ups = {u for s in w.sites for u in s}
    assert all(x not in ups for x in w.lg_ases)
    assert all(w.graph.tier[x] < 3 for x in w.lg_ases)
