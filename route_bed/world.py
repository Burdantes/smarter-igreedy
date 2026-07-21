"""Ground truth + the unified measurement device.

Inference may touch the true routing solution ONLY via measure(); direct
reads raise BoundaryError inside inference_mode. This is the routing
analogue of utils.LockedLocationDict.

There is ONE measurement device: a probe issues a traceroute from its host
AS toward the anycast deployment. Probes live on both user-group stubs
(task-capable) and transit ASes (audit-capable) — the same device, differing
only in where it sits. A measurement from a user-group probe resolves that
group's catchment directly (task); a measurement from a transit probe
reveals that transit's route, i.e. transferable policy (audit). The old
looking_glass was just "a probe that happens to sit on a transit AS", so it
is now a limited, sampled fleet (audit_probe_frac), not a free query at
every transit.
"""
from contextlib import contextmanager

from route_bed.as_graph import sample_policy
from route_bed.bgp_sim import run_bgp


class BoundaryError(RuntimeError):
    """Raised when inference code touches ground truth directly."""


class RoutingWorld:
    def __init__(self, graph, sites, policy, solution, task_probes,
                 audit_probes):
        self.graph = graph
        self.sites = sites
        self._policy = policy
        self._solution = solution
        self.task_probes = sorted(task_probes)    # probes on user-group stubs
        self.audit_probes = sorted(audit_probes)  # probes on transit ASes
        self._task_set = set(task_probes)
        self._audit_set = set(audit_probes)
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

    # --- the measurement device (allowed while locked; spends budget) ---
    def measure(self, x):
        """Traceroute from the probe at AS x toward the anycast deployment.
        One device; the reading counts as a TASK if x hosts a user-group
        probe, else an AUDIT (a transit probe). Raises if no probe is at x.
        """
        if x in self._task_set:
            self.task_count += 1
        elif x in self._audit_set:
            self.audit_count += 1
        else:
            raise ValueError(f'no probe at AS {x}')
        return self._solution.path(x)


@contextmanager
def inference_mode(world):
    world.locked = True
    try:
        yield world
    finally:
        world.locked = False


def build_world(graph, sites, p_dev, probe_frac, rng, audit_probe_frac=1.0,
                max_policy_tries=50):
    """Build a world with a probe fleet spanning both tiers:

    - task probes: probe_frac of the user-group stubs.
    - audit probes: audit_probe_frac of the transit ASes (excluding site
      upstreams, which trivially know their own route). audit_probe_frac=1.0
      (default) places a probe at every transit — the old "looking glass at
      every transit" behaviour, kept as a limiting case and for
      reproducibility. Values < 1.0 model a realistic, limited transit
      fleet.
    """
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
    task_probes = [int(g) for g in
                   rng.choice(stubs, size=n_probes, replace=False)]
    transit_pool = [x for x in graph.transits if x not in upstreams]
    if audit_probe_frac >= 1.0:
        audit_probes = transit_pool  # all transits; leaves rng stream intact
    else:
        n_audit = max(1, round(audit_probe_frac * len(transit_pool)))
        audit_probes = [int(x) for x in
                        rng.choice(transit_pool, size=n_audit, replace=False)]
    return RoutingWorld(graph, sites, policy, solution, task_probes,
                        audit_probes)
