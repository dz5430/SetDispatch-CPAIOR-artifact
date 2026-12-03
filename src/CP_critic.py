# -*- coding: utf-8 -*-
"""
CP critic for cost-objective PMS with hard deadlines + outsourcing.

The critic evaluates a RESIDUAL dispatching state
    state = (jobs, q)
where jobs = remaining (unscheduled, not outsourced) jobs with fields
    rho_i (release), eps_i (hard deadline), tau_ij, cost_ij, e_i
and q = (q_1..q_m) machine availability times. Machine j can host job i in
the start window [max(rho_i, q_j), eps_i - tau_ij].

It answers two questions (scoping doc §4.1):
  Signal 1 (feasibility): can ALL remaining jobs still run in-house?
  Signal 2 (cost-to-go):  lower/upper bounds on the optimal residual cost
                          (in-house or outsource per job).

VARIANTS (all testable head-to-head, cheapest first):

  V0  agg   : Pairwise energetic-reasoning relaxation (pure Python, no
              solver). For every window [a, b) formed by release/deadline
              values: jobs that must run entirely inside the window
              (rho_i >= a, eps_i <= b) need sum(min_j tau_ij) units of
              machine time; available time is sum_j max(0, b - max(q_j, a)).
              Necessary condition only: verdict INFEASIBLE is exact,
              verdict FEASIBLE means "not disproved". O(n^2) windows.

  V1  sat   : Full CP-SAT feasibility model. Optional interval per
              (job, machine), ExactlyOne over presences, NoOverlap per
              machine. Decision problem, no objective.

  V2  satred: V1 + redundant pooled-cumulative constraint: one envelope
              interval per job (duration min_j tau_ij, start tied to the
              chosen machine start) in an AddCumulative with capacity m.
              Adds cross-machine energetic propagation; tests the classic
              CP wisdom that redundant global constraints pay off exactly
              on infeasible/tight instances.

  V3  cost  : Cost-to-go CP-SAT model. Adds an outsourcing literal u_i per
              job (ExactlyOne over presences + u_i) and minimizes
              sum c_ij x_ij + sum e_i u_i under a time limit. Returns
              (lb, ub, status): lb = best proven bound (valid cost-to-go
              lower bound for the critic), ub = incumbent completion.
              Always feasible (all-outsource), so it also subsumes Signal 1:
              in-house feasibility <=> exists solution with all u_i = 0
              (not checked by V3 directly; use V1/V2 for that).

Intended duo usage: V0 as a free prefilter; V1 or V2 (whichever wins the
benchmark) as the exact feasibility oracle; V3 at a small time limit for
value estimates / neural-critic training labels.

All solves are single-threaded (num_workers=1) for honest latency numbers
in the dispatch loop; lift this for offline label generation.
"""

import time as _time

from ortools.sat.python import cp_model


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------
class ResidualState:
    """jobs: list of dicts with keys 'rho', 'eps', 'tau', 'cost', 'e';
    tau/cost are lists over machines (len m). q: list of machine-available
    times."""

    def __init__(self, jobs, q):
        self.jobs = jobs
        self.q = list(q)

    @property
    def m(self):
        return len(self.q)

    @classmethod
    def from_instance(cls, rho, eps, tau_im, cost_im, out_cost, q=None,
                      remaining=None):
        n = len(rho)
        m = len(tau_im[0])
        if q is None:
            q = [0] * m
        if remaining is None:
            remaining = range(n)
        jobs = [{"rho": int(rho[i]), "eps": int(eps[i]),
                 "tau": [int(t) for t in tau_im[i]],
                 "cost": [int(c) for c in cost_im[i]],
                 "e": int(out_cost[i]), "idx": i}
                for i in remaining]
        return cls(jobs, q)


# ---------------------------------------------------------------------------
# V0: energetic-reasoning relaxation (no solver)
# ---------------------------------------------------------------------------
def check_agg(state):
    """Returns (verdict, elapsed). verdict: 'INFEASIBLE' (exact) or
    'MAYBE_FEASIBLE' (not disproved)."""
    t0 = _time.perf_counter()
    jobs, q = state.jobs, state.q
    if not jobs:
        return "MAYBE_FEASIBLE", _time.perf_counter() - t0

    # Quick per-job check: some job has no machine window at all
    for jb in jobs:
        if all(max(jb["rho"], q[j]) + jb["tau"][j] > jb["eps"]
               for j in range(len(q))):
            return "INFEASIBLE", _time.perf_counter() - t0

    starts = sorted({jb["rho"] for jb in jobs} | {min(q)})
    ends = sorted({jb["eps"] for jb in jobs})
    minp = {id(jb): min(jb["tau"]) for jb in jobs}

    for a in starts:
        for b in ends:
            if b <= a:
                continue
            demand = sum(minp[id(jb)] for jb in jobs
                         if jb["rho"] >= a and jb["eps"] <= b)
            if demand == 0:
                continue
            supply = sum(max(0, b - max(qj, a)) for qj in q)
            if demand > supply:
                return "INFEASIBLE", _time.perf_counter() - t0
    return "MAYBE_FEASIBLE", _time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Shared CP-SAT model builder
# ---------------------------------------------------------------------------
def _build_intervals(model, state, allow_outsource):
    """Creates per-(job, machine) optional intervals. Returns
    (x, starts, intervals_by_machine, u) where u is None unless
    allow_outsource."""
    m = state.m
    x = {}          # (job_pos, j) -> presence literal
    starts = {}
    by_machine = [[] for _ in range(m)]
    u = {} if allow_outsource else None

    for p, jb in enumerate(state.jobs):
        presences = []
        for j in range(m):
            lo = max(jb["rho"], state.q[j])
            hi = jb["eps"] - jb["tau"][j]
            if hi < lo:
                continue  # machine j cannot host job p at all
            pres = model.new_bool_var(f"x_{p}_{j}")
            s = model.new_int_var(lo, hi, f"s_{p}_{j}")
            iv = model.new_optional_interval_var(
                s, jb["tau"][j], s + jb["tau"][j], pres, f"iv_{p}_{j}")
            x[p, j] = pres
            starts[p, j] = s
            by_machine[j].append(iv)
            presences.append(pres)

        if allow_outsource:
            u[p] = model.new_bool_var(f"u_{p}")
            presences.append(u[p])
        if not presences:
            model.add_bool_or([])  # no option at all -> infeasible model
        else:
            model.add_exactly_one(presences)

    for j in range(m):
        if by_machine[j]:
            model.add_no_overlap(by_machine[j])
    return x, starts, by_machine, u


def _add_redundant_cumulative(model, state, x, starts):
    """Envelope interval per job (duration min_j tau_ij), start tied to the
    chosen machine's start, pooled AddCumulative with capacity m."""
    m = state.m
    env_intervals, demands = [], []
    horizon = max(jb["eps"] for jb in state.jobs)
    for p, jb in enumerate(state.jobs):
        opts = [j for j in range(m) if (p, j) in x]
        if not opts:
            continue
        dmin = min(jb["tau"][j] for j in opts)
        lo = min(max(jb["rho"], state.q[j]) for j in opts)
        hi = max(jb["eps"] - jb["tau"][j] for j in opts)
        es = model.new_int_var(lo, hi, f"es_{p}")
        for j in opts:
            model.add(es == starts[p, j]).only_enforce_if(x[p, j])
        env_intervals.append(
            model.new_interval_var(es, dmin, es + dmin, f"env_{p}"))
        demands.append(1)
    if env_intervals:
        model.add_cumulative(env_intervals, demands, m)


def _solve(model, time_limit, workers=1):
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    t0 = _time.perf_counter()
    status = solver.solve(model)
    return solver, status, _time.perf_counter() - t0


_STATUS_NAME = {cp_model.OPTIMAL: "OPTIMAL", cp_model.FEASIBLE: "FEASIBLE",
                cp_model.INFEASIBLE: "INFEASIBLE",
                cp_model.MODEL_INVALID: "MODEL_INVALID",
                cp_model.UNKNOWN: "UNKNOWN"}


# ---------------------------------------------------------------------------
# V1 / V2: feasibility oracles
# ---------------------------------------------------------------------------
def check_sat(state, time_limit=1.0, redundant_cumulative=False, workers=1):
    """Signal 1. Returns (verdict, elapsed): 'FEASIBLE' | 'INFEASIBLE'
    | 'UNKNOWN' (time limit hit)."""
    if not state.jobs:
        return "FEASIBLE", 0.0
    model = cp_model.CpModel()
    x, starts, _, _ = _build_intervals(model, state, allow_outsource=False)
    if redundant_cumulative:
        _add_redundant_cumulative(model, state, x, starts)
    _, status, elapsed = _solve(model, time_limit, workers)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "FEASIBLE", elapsed
    if status == cp_model.INFEASIBLE:
        return "INFEASIBLE", elapsed
    return "UNKNOWN", elapsed


# ---------------------------------------------------------------------------
# V3: cost-to-go model
# ---------------------------------------------------------------------------
def cost_to_go_detailed(state, time_limit=2.0, workers=1, hint_all_out=True):
    """Signal 2, with the bookkeeping an online critic has to report.

    Returns a dict:
        lb        proven lower bound on residual cost (valid cost-to-go bound)
        ub        incumbent completion cost, None if none was found in time
        plan      per job ('OUT', e_i) or ('M', j, start, c_ij); None if no
                  incumbent
        status    solver status NAME, kept distinct on purpose: UNKNOWN is a
                  time-limit result and is NOT an infeasibility certificate
        proven    status == OPTIMAL, i.e. lb == ub for the residual
        build_s   CP model construction (charged to the policy's wall clock,
                  not hidden inside "solver time")
        solve_s   solver wall-clock only
        wall_s    build_s + solve_s
    """
    t_build = _time.perf_counter()
    if not state.jobs:
        return dict(lb=0.0, ub=0.0, plan=[], status="OPTIMAL", proven=True,
                    build_s=0.0, solve_s=0.0, wall_s=0.0)
    model = cp_model.CpModel()
    x, starts, _, u = _build_intervals(model, state, allow_outsource=True)

    terms = []
    for p, jb in enumerate(state.jobs):
        for j in range(state.m):
            if (p, j) in x:
                terms.append(jb["cost"][j] * x[p, j])
        terms.append(jb["e"] * u[p])
    model.minimize(sum(terms))

    if hint_all_out:  # trivial incumbent: outsource everything
        for p in range(len(state.jobs)):
            model.add_hint(u[p], 1)
    build_s = _time.perf_counter() - t_build

    solver, status, solve_s = _solve(model, time_limit, workers)
    name = _STATUS_NAME.get(status, str(status))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # No incumbent. lb=0.0 is the trivial valid bound; the caller must use
        # an independent fallback (all-outsource) rather than treat this as
        # infeasible.
        return dict(lb=0.0, ub=None, plan=None, status=name, proven=False,
                    build_s=build_s, solve_s=solve_s,
                    wall_s=build_s + solve_s)

    plan = []
    for p, jb in enumerate(state.jobs):
        if solver.value(u[p]):
            plan.append(("OUT", jb["e"]))
        else:
            for j in range(state.m):
                if (p, j) in x and solver.value(x[p, j]):
                    plan.append(("M", j, solver.value(starts[p, j]),
                                 jb["cost"][j]))
                    break
    return dict(lb=solver.best_objective_bound, ub=solver.objective_value,
                plan=plan, status=name, proven=(status == cp_model.OPTIMAL),
                build_s=build_s, solve_s=solve_s, wall_s=build_s + solve_s)


def cost_to_go(state, time_limit=2.0, workers=1, hint_all_out=True):
    """Legacy 4-tuple view of `cost_to_go_detailed`: (lb, ub, plan, elapsed),
    where elapsed is solver time only. Kept for CP_critic_benchmark.py."""
    r = cost_to_go_detailed(state, time_limit, workers, hint_all_out)
    return r["lb"], r["ub"], r["plan"], r["solve_s"]


# ---------------------------------------------------------------------------
# Duo pipeline: cheap first, exact only when needed
# ---------------------------------------------------------------------------
def duo_feasibility(state, time_limit=1.0, redundant_cumulative=True):
    """V0 prefilter, then V1/V2 only if V0 cannot disprove.
    Returns (verdict, total_elapsed, used_cp)."""
    verdict, t_agg = check_agg(state)
    if verdict == "INFEASIBLE":
        return "INFEASIBLE", t_agg, False
    verdict, t_cp = check_sat(state, time_limit,
                              redundant_cumulative=redundant_cumulative)
    return verdict, t_agg + t_cp, True
