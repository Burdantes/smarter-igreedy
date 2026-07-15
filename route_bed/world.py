"""Ground truth + the measurement API. The ONLY channels through which
inference may touch the true routing solution are traceroute() and
looking_glass(); direct reads raise BoundaryError inside inference_mode.
This is the routing analogue of utils.LockedLocationDict."""
from contextlib import contextmanager

from route_bed.as_graph import sample_policy
from route_bed.bgp_sim import run_bgp


class BoundaryError(RuntimeError):
    """Raised when inference code touches ground truth directly."""


class RoutingWorld:
    def __init__(self, graph, sites, policy, solution, probe_groups,
                 lg_ases):
        self.graph = graph
        self.sites = sites
        self._policy = policy
        self._solution = solution
        self.probe_groups = sorted(probe_groups)
        self.lg_ases = sorted(lg_ases)
        self._probe_set = set(probe_groups)
        self._lg_set = set(lg_ases)
        self.locked = False
        self.task_count = 0
        self.audit_count = 0

    # --- ground truth (evaluation only) ---
    def _guard(self):
        if self.locked:
            raise BoundaryError('ground truth accessed during inference')

    def true_path(self, u):
        self._guard()
        return self._solution.path(u)

    def true_site(self, u):
        self._guard()
        return int(self._solution.site[u])

    @property
    def policy(self):
        self._guard()
        return self._policy

    # --- measurement channels (allowed while locked; they spend budget) ---
    def traceroute(self, g):
        if g not in self._probe_set:
            raise ValueError(f'no probe in user group {g}')
        self.task_count += 1
        return self._solution.path(g)

    def looking_glass(self, x):
        if x not in self._lg_set:
            raise ValueError(f'no looking glass at AS {x}')
        self.audit_count += 1
        return self._solution.path(x)


@contextmanager
def inference_mode(world):
    world.locked = True
    try:
        yield world
    finally:
        world.locked = False


def build_world(graph, sites, p_dev, probe_frac, rng, max_policy_tries=50):
    upstreams = {u for ups in sites for u in ups}
    for _ in range(max_policy_tries):
        policy = sample_policy(graph, p_dev, rng, exclude_dev=upstreams)
        solution = run_bgp(graph, sites, policy)
        if solution is not None:
            break
    else:
        raise RuntimeError('no converging policy found')
    stubs = graph.stubs
    n_probes = max(1, round(probe_frac * len(stubs)))
    probe_groups = [int(g) for g in
                    rng.choice(stubs, size=n_probes, replace=False)]
    lg_ases = [x for x in graph.transits if x not in upstreams]
    return RoutingWorld(graph, sites, policy, solution, probe_groups,
                        lg_ases)
