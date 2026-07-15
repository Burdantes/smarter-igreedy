import numpy as np
import pytest

from route_bed.as_graph import (CUSTOMER, PEER, PROVIDER,
                                generate_as_graph, place_anycast_sites,
                                sample_policy)


def test_generate_shapes_and_tiers():
    rng = np.random.default_rng(0)
    g = generate_as_graph(n_ases=100, n_tier1=4, frac_mid=0.3, rng=rng)
    assert g.n_ases == 100
    assert g.tier.count(1) == 4
    assert g.tier.count(2) == 30
    assert len(g.stubs) == 66
    assert set(g.stubs) | set(g.transits) == set(range(100))


def test_relationships_are_symmetric():
    rng = np.random.default_rng(1)
    g = generate_as_graph(n_ases=80, n_tier1=4, frac_mid=0.25, rng=rng)
    inverse = {CUSTOMER: PROVIDER, PROVIDER: CUSTOMER, PEER: PEER}
    for u in range(g.n_ases):
        for v, r in g.rel[u].items():
            assert g.rel[v][u] == inverse[r]


def test_provider_hierarchy_is_acyclic():
    # providers always have a smaller AS id, so any u -> provider chain
    # strictly decreases: the customer->provider hierarchy cannot cycle
    rng = np.random.default_rng(2)
    g = generate_as_graph(n_ases=200, n_tier1=5, frac_mid=0.25, rng=rng)
    for u in range(g.n_ases):
        for p in g.providers(u):
            assert p < u


def test_every_stub_has_a_provider():
    rng = np.random.default_rng(3)
    g = generate_as_graph(n_ases=150, n_tier1=4, frac_mid=0.2, rng=rng)
    for s in g.stubs:
        assert len(g.providers(s)) >= 1


def test_sites_distinct_transit_upstreams():
    rng = np.random.default_rng(4)
    g = generate_as_graph(n_ases=200, n_tier1=5, frac_mid=0.25, rng=rng)
    sites = place_anycast_sites(g, k_sites=6, rng=rng)
    all_ups = [u for ups in sites for u in ups]
    assert len(sites) == 6
    assert len(all_ups) == len(set(all_ups))
    assert all(g.tier[u] == 2 for u in all_ups)
    assert all(len(ups) >= 1 for ups in sites)


def test_policy_covers_all_neighbors_and_respects_exclusions():
    rng = np.random.default_rng(5)
    g = generate_as_graph(n_ases=100, n_tier1=4, frac_mid=0.3, rng=rng)
    pol = sample_policy(g, p_dev=1.0, rng=rng, exclude_dev=(50, 51))
    for u in range(g.n_ases):
        assert set(pol.tiebreak[u]) == set(g.rel[u])
        ranks = sorted(pol.tiebreak[u].values())
        assert ranks == list(range(len(ranks)))
    assert 50 not in pol.lp_dev and 51 not in pol.lp_dev
    # p_dev=1.0: every non-excluded AS with neighbors deviates
    assert all(u in pol.lp_dev or u in (50, 51)
               for u in range(g.n_ases) if g.rel[u])
    # deviations point at real neighbors
    assert all(v in g.rel[u] for u, v in pol.lp_dev.items())


def test_hidden_links_knob_reserved():
    with pytest.raises(NotImplementedError):
        generate_as_graph(n_ases=50, n_tier1=3, frac_mid=0.3,
                          hidden_peer_frac=0.1,
                          rng=np.random.default_rng(0))


def test_generation_deterministic_given_seed():
    g1 = generate_as_graph(n_ases=120, n_tier1=4, frac_mid=0.25,
                           rng=np.random.default_rng(42))
    g2 = generate_as_graph(n_ases=120, n_tier1=4, frac_mid=0.25,
                           rng=np.random.default_rng(42))
    assert g1.rel == g2.rel and g1.tier == g2.tier
