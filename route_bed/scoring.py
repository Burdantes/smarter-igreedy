"""Scoring predicted routes against ground truth (evaluation phase only —
the world must be unlocked; the truth accessors enforce that)."""


def prefix_overlap(pred_path, true_path):
    k = 0
    for a, b in zip(pred_path, true_path):
        if a != b:
            break
        k += 1
    return k / max(len(pred_path), len(true_path))


def score_predictions(preds, world, groups):
    """preds: {group: (site, path) or None}. Missing/None predictions
    score 0 on all three metrics."""
    exact = overlap = site_ok = 0.0
    for g in groups:
        true_path = world.true_path(g)
        true_site = world.true_site(g)
        p = preds.get(g)
        if p is None:
            continue
        site, path = p
        exact += path == true_path
        overlap += prefix_overlap(path, true_path)
        site_ok += site == true_site
    n = len(groups)
    return {'exact': exact / n, 'overlap': overlap / n, 'site': site_ok / n}
