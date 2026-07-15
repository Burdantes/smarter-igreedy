"""Gao-Rexford BGP propagation to a deterministic fixed point.

Selection at AS u among candidate routes:
  1. class rank: 0 if the offering neighbor is u's lp_dev choice, else
     customer=1 < peer=2 < provider=3
  2. shorter AS path
  3. u's tie-break rank of the neighbor
Export rule: a route learned from a customer (or a site seed) is exported
to every neighbor; peer/provider-learned routes are exported to customers
only. Valley-freeness of every emitted path follows from the export rule
alone. Convergence is NOT guaranteed once lp_dev deviations exist, so
run_bgp returns None when the round cap is hit and callers resample the
policy (the effective prior is "policies that converge").
"""
from collections import namedtuple

import numpy as np

from route_bed.as_graph import CUSTOMER, PEER, PROVIDER

CLASS_RANK = {CUSTOMER: 1, PEER: 2, PROVIDER: 3}
SEED = 'seed'

Route = namedtuple('Route', 'cls plen tb nbr learned site path')
# cls/plen/tb: the preference key. nbr: next hop (-1 for seeds).
# learned: relationship the route was learned over (SEED for site seeds).
# path: tuple of AS ids from the owner to the site upstream.


def _key(r):
    return (r.cls, r.plen, r.tb)


class RoutingSolution:
    def __init__(self, next_hop, site):
        self.next_hop = next_hop  # int32; -1 terminal, -2 no route
        self.site = site          # int16; -1 no route

    def path(self, u):
        out = [u]
        while self.next_hop[out[-1]] >= 0:
            out.append(int(self.next_hop[out[-1]]))
        return tuple(out)

    def has_route(self, u):
        return self.site[u] >= 0


def run_bgp(graph, sites, policy, max_rounds=60):
    n = graph.n_ases
    seed = {}
    for s, ups in enumerate(sites):
        for u in ups:
            if u in seed:
                raise ValueError('an AS may host at most one site')
            seed[u] = Route(cls=CLASS_RANK[CUSTOMER], plen=1, tb=-1, nbr=-1,
                            learned=SEED, site=s, path=(u,))
    routes = {u: seed.get(u) for u in range(n)}

    for _ in range(max_rounds):
        new = {}
        for u in range(n):
            best = seed.get(u)
            for v, rel_v in graph.rel[u].items():
                rv = routes[v]
                if rv is None or u in rv.path:
                    continue
                # export check at v: peer/provider-learned routes are only
                # given to v's customers
                if rv.learned not in (CUSTOMER, SEED) \
                        and graph.rel[v][u] != CUSTOMER:
                    continue
                cls = 0 if policy.lp_dev.get(u) == v else CLASS_RANK[rel_v]
                cand = Route(cls=cls, plen=rv.plen + 1,
                             tb=policy.tiebreak[u][v], nbr=v, learned=rel_v,
                             site=rv.site, path=(u,) + rv.path)
                if best is None or _key(cand) < _key(best):
                    best = cand
            new[u] = best
        if new == routes:
            break
        routes = new
    else:
        return None

    next_hop = np.full(n, -2, dtype=np.int32)
    site = np.full(n, -1, dtype=np.int16)
    for u, r in routes.items():
        if r is not None:
            next_hop[u] = r.nbr
            site[u] = r.site
    return RoutingSolution(next_hop=next_hop, site=site)


def is_valley_free(path, graph):
    """Steps classify as up (via a provider), across (peer), down (via a
    customer). Valid shape: up* across? down* with at most one peer step."""
    state = 'up'
    seen_peer = False
    for i in range(len(path) - 1):
        step = graph.rel[path[i]][path[i + 1]]
        if step == PROVIDER:
            if state != 'up':
                return False
        elif step == PEER:
            if state != 'up' or seen_peer:
                return False
            seen_peer = True
            state = 'down'
        else:  # CUSTOMER: going down
            state = 'down'
    return True
