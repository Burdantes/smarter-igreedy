import pytest

from route_bed.scoring import prefix_overlap, score_predictions
from route_bed.tests.fixtures import small_world


def test_prefix_overlap():
    assert prefix_overlap((1, 2, 3), (1, 2, 3)) == 1.0
    assert prefix_overlap((1, 2, 4), (1, 2, 3)) == pytest.approx(2 / 3)
    assert prefix_overlap((9, 2, 3), (1, 2, 3)) == 0.0
    assert prefix_overlap((1, 2), (1, 2, 3, 4)) == pytest.approx(2 / 4)


def test_score_predictions_counts():
    w = small_world()
    groups = w.graph.stubs[:10]
    preds = {}
    for i, g in enumerate(groups):
        if i < 5:
            preds[g] = (w.true_site(g), w.true_path(g))   # exact
        elif i < 8:
            preds[g] = (-9, (g, -9))   # wrong site, wrong path after hop 1
        # last two groups: no prediction -> 0 on all metrics
    s = score_predictions(preds, w, groups)
    assert s['exact'] == pytest.approx(0.5)
    assert s['site'] == pytest.approx(0.5)
    # 5 exact contribute 1.0 each; the 3 wrong ones share only the first
    # hop (overlap 1/max(2, len_true) <= 0.5); 2 missing contribute 0
    assert 0.5 < s['overlap'] <= 0.65 + 1e-9


def test_score_predictions_requires_unlocked_world():
    from route_bed.world import BoundaryError, inference_mode
    w = small_world()
    groups = w.graph.stubs[:3]
    with inference_mode(w):
        with pytest.raises(BoundaryError):
            score_predictions({}, w, groups)
