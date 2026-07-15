"""Shared builders for route_bed tests. Later tasks append helpers here."""
from route_bed.as_graph import ASGraph, PEER, PROVIDER, Policy, add_link


def build_graph(n, tier, links):
    """links: (u, v, rel_of_v_for_u) triples."""
    rel = {u: {} for u in range(n)}
    for u, v, r in links:
        add_link(rel, u, v, r)
    return ASGraph(n_ases=n, rel=rel, tier=tier)


def flat_policy(graph, prefer=None):
    """Deterministic tie-breaks by ascending neighbor id; optional lp_dev."""
    tiebreak = {u: {v: rank for rank, v in enumerate(sorted(graph.rel[u]))}
                for u in range(graph.n_ases)}
    return Policy(tiebreak=tiebreak, lp_dev=dict(prefer or {}))


# The six-AS fixture:
#   0 -- 1        tier-1 peers
#   2 -> 0        2's provider is 0
#   3 -> 1        3's provider is 1
#   4 -> {2}      stubs
#   5 -> {2, 3}
def six_as_graph():
    return build_graph(
        6, [1, 1, 2, 2, 3, 3],
        [(0, 1, PEER),
         (2, 0, PROVIDER), (3, 1, PROVIDER),
         (4, 2, PROVIDER), (5, 2, PROVIDER), (5, 3, PROVIDER)])
