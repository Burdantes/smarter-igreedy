import numpy as np

from route_bed.as_graph import (PEER, PROVIDER, generate_as_graph,
                                place_anycast_sites, sample_policy)
from route_bed.bgp_sim import is_valley_free, run_bgp
from route_bed.tests.fixtures import build_graph, flat_policy, six_as_graph


def test_hand_computed_paths_single_site():
    # Site 0 homed at AS 3. Worked fixed point:
    #   3: seed (3,)               1: via customer 3 -> (1, 3)
    #   0: via peer 1 -> (0, 1, 3) (1's route is customer-learned, so
    #                               it IS exported to peers)
    #   2: via provider 0 -> (2, 0, 1, 3) (0's peer-learned route is
    #                               exported to customers only -> 2 gets it)
    #   5: (5, 3) beats (5, 2, 0, 1, 3) on length
    #   4: only choice (4, 2, 0, 1, 3)
    g = six_as_graph()
    sol = run_bgp(g, sites=[[3]], policy=flat_policy(g))
    assert sol.path(3) == (3,)
    assert sol.path(1) == (1, 3)
    assert sol.path(0) == (0, 1, 3)
    assert sol.path(2) == (2, 0, 1, 3)
    assert sol.path(5) == (5, 3)
    assert sol.path(4) == (4, 2, 0, 1, 3)
    assert all(sol.site[u] == 0 for u in range(6))


def test_tiebreak_decides_equal_routes():
    # Two sites at 2 and 3: AS 5 has two provider routes of equal length;
    # its tie-break ranking decides.
    g = six_as_graph()
    pol = flat_policy(g)  # 5 ranks neighbor 2 before 3
    sol = run_bgp(g, sites=[[2], [3]], policy=pol)
    assert sol.path(5) == (5, 2) and sol.site[5] == 0
    pol.tiebreak[5] = {3: 0, 2: 1}
    sol = run_bgp(g, sites=[[2], [3]], policy=pol)
    assert sol.path(5) == (5, 3) and sol.site[5] == 1


def test_customer_route_preferred_over_peer_route():
    # Sites at 2 and 3: AS 0 hears site 0 from its CUSTOMER 2 (len 2) and
    # site 1 from its PEER 1 (len 3). Customer class wins.
    g = six_as_graph()
    sol = run_bgp(g, sites=[[2], [3]], policy=flat_policy(g))
    assert sol.path(0) == (0, 2) and sol.site[0] == 0


def test_lp_dev_overrides_length():
    # lp_dev promotes neighbor 2's route to class 0 at AS 5: the len-5
    # detour via 2 beats the direct len-2 route via 3.
    g = six_as_graph()
    sol = run_bgp(g, sites=[[3]], policy=flat_policy(g, prefer={5: 2}))
    assert sol.path(5) == (5, 2, 0, 1, 3)


def test_peer_learned_route_not_exported_to_peer():
    # 0 -- 1 peers, 0 -- 2 peers; site homed at 1. AS 0 learns the route
    # over its peer edge; peer-learned routes go to customers only, so
    # peer 2 never hears it.
    g = build_graph(3, [1, 1, 2],
                    [(0, 1, PEER), (0, 2, PEER)])
    sol = run_bgp(g, sites=[[1]], policy=flat_policy(g))
    assert sol.has_route(0)
    assert not sol.has_route(2)


def test_bad_gadget_returns_none():
    # 0,1,2 mutual peers, 3 customer of all three, site at 3. Each peer
    # lp_dev-prefers the next peer's route over its own customer route:
    # the classic oscillator under synchronous updates.
    g = build_graph(4, [1, 1, 1, 3],
                    [(0, 1, PEER), (1, 2, PEER), (0, 2, PEER),
                     (3, 0, PROVIDER), (3, 1, PROVIDER), (3, 2, PROVIDER)])
    pol = flat_policy(g, prefer={0: 1, 1: 2, 2: 0})
    assert run_bgp(g, sites=[[3]], policy=pol) is None


def test_all_emitted_paths_are_valley_free():
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(5):
        g = generate_as_graph(n_ases=150, n_tier1=4, frac_mid=0.25, rng=rng)
        sites = place_anycast_sites(g, k_sites=4, rng=rng)
        ups = {u for s in sites for u in s}
        pol = sample_policy(g, p_dev=0.3, rng=rng, exclude_dev=ups)
        sol = run_bgp(g, sites, pol)
        if sol is None:
            continue
        for u in range(g.n_ases):
            if sol.has_route(u):
                assert is_valley_free(sol.path(u), g)
                checked += 1
    assert checked > 0


def test_deterministic():
    rng = np.random.default_rng(8)
    g = generate_as_graph(n_ases=100, n_tier1=4, frac_mid=0.25, rng=rng)
    sites = place_anycast_sites(g, k_sites=3, rng=rng)
    pol = sample_policy(g, p_dev=0.15, rng=np.random.default_rng(9))
    s1 = run_bgp(g, sites, pol)
    s2 = run_bgp(g, sites, pol)
    assert s1 is not None
    assert (s1.next_hop == s2.next_hop).all() and (s1.site == s2.site).all()


def test_every_as_reaches_some_site_without_deviations():
    rng = np.random.default_rng(10)
    g = generate_as_graph(n_ases=150, n_tier1=4, frac_mid=0.25, rng=rng)
    sites = place_anycast_sites(g, k_sites=4, rng=rng)
    sol = run_bgp(g, sites, sample_policy(g, p_dev=0.0, rng=rng))
    assert sol is not None
    assert all(sol.has_route(u) for u in range(g.n_ases))
