"""Synthetic AS-level topology with Gao-Rexford business relationships.

Conventions:
- rel[u][v] is the relationship of v FROM u's perspective:
  'customer' = v is u's customer, 'peer', 'provider' = v is u's provider.
- Provider edges always point to a lower AS id (tier-1 ids are lowest),
  so the customer->provider hierarchy is acyclic by construction and the
  graph is Gao-Rexford-safe absent local-pref deviations.
"""
from dataclasses import dataclass

import numpy as np

CUSTOMER = 'customer'
PEER = 'peer'
PROVIDER = 'provider'

_INVERSE = {CUSTOMER: PROVIDER, PROVIDER: CUSTOMER, PEER: PEER}


@dataclass
class ASGraph:
    n_ases: int
    rel: dict    # rel[u][v] -> CUSTOMER | PEER | PROVIDER (v's role for u)
    tier: list   # tier[u] in {1, 2, 3}; 3 = stub

    @property
    def stubs(self):
        return [u for u in range(self.n_ases) if self.tier[u] == 3]

    @property
    def transits(self):
        return [u for u in range(self.n_ases) if self.tier[u] < 3]

    def providers(self, u):
        return [v for v, r in self.rel[u].items() if r == PROVIDER]


def add_link(rel, u, v, rel_of_v_for_u):
    rel[u][v] = rel_of_v_for_u
    rel[v][u] = _INVERSE[rel_of_v_for_u]


def generate_as_graph(n_ases=1000, n_tier1=8, frac_mid=0.25,
                      mid_peer_prob=0.02, hidden_peer_frac=0.0, rng=None):
    if hidden_peer_frac:
        raise NotImplementedError('hidden links are stage 2')
    rng = rng if rng is not None else np.random.default_rng()
    n_mid = int(frac_mid * n_ases)
    tier1 = list(range(n_tier1))
    mid = list(range(n_tier1, n_tier1 + n_mid))
    stubs = list(range(n_tier1 + n_mid, n_ases))
    rel = {u: {} for u in range(n_ases)}
    tier = [1] * n_tier1 + [2] * n_mid + [3] * len(stubs)

    for i, u in enumerate(tier1):
        for v in tier1[i + 1:]:
            add_link(rel, u, v, PEER)

    for u in mid:
        pool = tier1 + [m for m in mid if m < u]
        k = min(int(rng.integers(1, 3)), len(pool))
        for p in rng.choice(pool, size=k, replace=False):
            add_link(rel, u, int(p), PROVIDER)

    for i, u in enumerate(mid):
        for v in mid[i + 1:]:
            if v not in rel[u] and rng.random() < mid_peer_prob:
                add_link(rel, u, v, PEER)

    for u in stubs:
        k = min(int(rng.integers(1, 4)), len(mid))
        for p in rng.choice(mid, size=k, replace=False):
            add_link(rel, u, int(p), PROVIDER)

    return ASGraph(n_ases=n_ases, rel=rel, tier=tier)


def place_anycast_sites(graph, k_sites, rng, upstreams_per_site=(1, 2)):
    """Each site = a distinct set of tier-2 upstream ASes announcing the
    prefix. Upstream ASes are unique across sites."""
    pool = list(rng.permutation([u for u in graph.transits
                                 if graph.tier[u] == 2]))
    sites, i = [], 0
    for _ in range(k_sites):
        k = int(rng.integers(upstreams_per_site[0],
                             upstreams_per_site[1] + 1))
        sites.append([int(a) for a in pool[i:i + k]])
        i += k
    if any(len(s) == 0 for s in sites):
        raise ValueError('not enough transit ASes for the requested sites')
    return sites


@dataclass
class Policy:
    tiebreak: dict   # tiebreak[u][v] = rank (lower preferred)
    lp_dev: dict     # u -> neighbor v preferred above every class


def sample_policy(graph, p_dev, rng, exclude_dev=()):
    exclude = set(exclude_dev)
    tiebreak, lp_dev = {}, {}
    for u in range(graph.n_ases):
        nbrs = list(graph.rel[u])
        tiebreak[u] = {int(v): rank
                       for rank, v in enumerate(rng.permutation(nbrs))}
        if nbrs and u not in exclude and rng.random() < p_dev:
            lp_dev[u] = int(rng.choice(nbrs))
    return Policy(tiebreak=tiebreak, lp_dev=lp_dev)
