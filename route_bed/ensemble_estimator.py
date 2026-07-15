"""Ensemble-of-worlds estimator: sample M policy worlds from the prior,
precompute each world's full routing solution ONCE, then treat every
observation as a pure filter (no re-simulation during a run).

Degeneracy fallback (v1 per the spec): when every world is filtered out,
weight uniformly over the worlds matching the most observations. MCMC
regeneration is a documented follow-up, only if this collapses in
practice."""
import collections

import numpy as np

from route_bed.as_graph import sample_policy
from route_bed.bgp_sim import run_bgp


class EnsembleEstimator:
    def __init__(self, graph, sites, p_dev, m_worlds, rng,
                 max_tries_factor=5):
        upstreams = {u for ups in sites for u in ups}
        self.upstream_site = {int(u): s
                              for s, ups in enumerate(sites) for u in ups}
        self.worlds = []
        tries = 0
        while len(self.worlds) < m_worlds:
            tries += 1
            if tries > max_tries_factor * m_worlds:
                raise RuntimeError('too many non-converging policy samples')
            policy = sample_policy(graph, p_dev, rng, exclude_dev=upstreams)
            sol = run_bgp(graph, sites, policy)
            if sol is not None:
                self.worlds.append(sol)
        self._reset()

    def _reset(self):
        m = len(self.worlds)
        self.alive = np.ones(m, dtype=bool)
        self.match = np.zeros(m, dtype=np.int64)
        self.observed = {}

    def fork(self):
        """Fresh filtering state over the SAME precomputed worlds."""
        clone = object.__new__(EnsembleEstimator)
        clone.worlds = self.worlds
        clone.upstream_site = self.upstream_site
        clone._reset()
        return clone

    def fork_state(self):
        """A copy that preserves the current filtering state."""
        clone = self.fork()
        clone.alive = self.alive.copy()
        clone.match = self.match.copy()
        clone.observed = dict(self.observed)
        return clone

    def observe(self, as_id, path):
        consistent = np.fromiter(
            (w.path(as_id) == path for w in self.worlds),
            dtype=bool, count=len(self.worlds))
        self.match += consistent
        self.alive &= consistent
        self.observed[as_id] = path

    def weights(self):
        if self.alive.any():
            w = self.alive.astype(float)
        else:
            w = (self.match == self.match.max()).astype(float)
        return w / w.sum()

    def predict(self, g):
        """Returns (site, path, majority_weight) for AS g."""
        if g in self.observed:
            path = self.observed[g]
            return self.upstream_site.get(path[-1], -1), path, 1.0
        w = self.weights()
        votes = collections.defaultdict(float)
        for wi, sol in zip(w, self.worlds):
            if wi > 0:
                votes[(int(sol.site[g]), sol.path(g))] += wi
        (site, path), weight = max(votes.items(),
                                   key=lambda kv: (kv[1], kv[0]))
        return site, path, weight

    def predict_all(self, groups):
        return {g: self.predict(g)[:2] for g in groups}

    def disagreement(self, g):
        return 1.0 - self.predict(g)[2]

    def total_uncertainty(self, groups):
        return float(np.mean([self.disagreement(g) for g in groups]))
