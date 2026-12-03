# -*- coding: utf-8 -*-
"""
Time-indexed MIP for cost-objective parallel-machine scheduling with hard
deadlines and outsourcing.

    R | r_i, dbar_i, rej | sum c_ij y_ij + sum e_i u_i

Derived from the general PMS model
`..\\Parallel machine scheduling\\Parallel_machine_discrete_time.py`
(`time_indexed_parallel_machine_model`, total tardiness), so the solver
wrapper, CSV schema and extraction code carry over. The correspondence, legacy
constraint by legacy constraint:

  legacy (tardiness)                     here (cost)
  -----------------------------------    -----------------------------------
  (1) assign_once   sum_{m,t} X = 1      (F2) serve_once  sum X + u_i = 1
                                              -- outsourcing added, so every
                                              job is served exactly once,
                                              in-house OR subcontracted
  (2) link_y_X      y = sum_t X          (F3) unchanged
  (3) respect_release  X = 0, t < rho    (F4) folded into the index set of X
  --                                     (F5) HARD DEADLINE, likewise folded:
                                              start variables with
                                              t > dbar_i - tau_im are never
                                              created. This is the delta that
                                              turns a due date into a hard
                                              constraint.
  (4) capacity_constr                    (F6) unchanged, over the reduced
                                              index set
  (5) start_time_def   S = sum t X       (F7) unchanged (bookkeeping only)
  (6) tardiness_def + Tardiness var      removed
      objective sum Tardiness            (F1) sum c_ij y_ij + sum e_i u_i

Enforcing (F4)/(F5) by variable elimination rather than by explicit `X == 0`
constraints shrinks the model. Its LP relaxation is equivalent to explicitly
fixing those same variables to zero. It is
also the one step of the rewrite that can fail silently -- an off-by-one in the
window either forbids a legal start or admits an illegal one, and the model
stays feasible either way because outsourcing absorbs the difference. So
`test_cost_mip.py` rebuilds the same formulation the naive way, with release
and deadline written out longhand over a full X grid, and asserts the two
reach the same optimum.

The model is always feasible (u_i = 1 for all i costs sum e_i), which gives the
reporting normalisation cost ratio = optimal cost / sum_i e_i in (0, 1].

param_data: dict keyed by batch id i, each:
    {
        "rho":  release time,
        "eps":  hard deadline (kept under the legacy key name),
        "tau":  {m: tau_im for each machine m},
        "cost": {m: c_im  for each machine m},
        "e":    outsourcing cost e_i,
    }
T        : time horizon (integer, number of discrete time points);
           T = max_i eps_i is sufficient (no start needed at/after that).
machines : iterable of machine labels (e.g., ["M1", "M2"])
"""

import pyomo.environ as pyo
from pms_cost_validation import validate_inputs


def _validate_parameters(param_data, machines, T=None):
    batches, machines = list(param_data), list(machines)
    if len(set(machines)) != len(machines):
        raise ValueError("Machine labels must be unique")
    r, d, p, c, e = validate_inputs(
        [param_data[i]['rho'] for i in batches],
        [param_data[i]['eps'] for i in batches],
        [[param_data[i]['tau'][j] for j in machines] for i in batches],
        [[param_data[i]['cost'][j] for j in machines] for i in batches],
        [param_data[i]['e'] for i in batches])
    if T is not None and (int(T) != T or T < int(d.max()) or T < 0):
        raise ValueError("Horizon must be an integer at least the largest deadline")
    return batches, machines


def time_indexed_pms_cost_model(param_data, T, machines, objective="cost", machine_ready=None):
    batch_list, machine_list = _validate_parameters(param_data, machines, T)
    ready = dict.fromkeys(machine_list, 0) if machine_ready is None else dict(machine_ready)
    if set(ready) != set(machine_list) or any(int(v) != v or v < 0 for v in ready.values()):
        raise ValueError("machine_ready must give a nonnegative integer for every machine")
    if objective not in ("cost", "count"):
        raise ValueError("Objective must be cost or count")
    model = pyo.ConcreteModel()

    # --- Sets ---
    model.Batches  = pyo.Set(initialize=batch_list)
    model.Machines = pyo.Set(initialize=machine_list)
    model.Time     = pyo.Set(initialize=range(T))

    # --- Parameters ---
    model.rho = pyo.Param(
        model.Batches,
        initialize={i: param_data[i]["rho"] for i in batch_list}
    )
    # eps = hard deadline dbar_i (legacy column name retained)
    model.eps = pyo.Param(
        model.Batches,
        initialize={i: param_data[i]["eps"] for i in batch_list}
    )
    model.tau = pyo.Param(
        model.Batches, model.Machines,
        initialize={(i, m): param_data[i]["tau"][m]
                    for i in batch_list for m in machine_list}
    )
    model.cost = pyo.Param(
        model.Batches, model.Machines,
        initialize={(i, m): param_data[i]["cost"][m]
                    for i in batch_list for m in machine_list}
    )
    model.e = pyo.Param(
        model.Batches,
        initialize={i: param_data[i]["e"] for i in batch_list}
    )

    # --- Feasible start-time window per (i, m):  rho_i <= t <= dbar_i - tau_im
    # (F4) + (F5) by variable support rather than explicit constraints:
    # equivalent to fixing the infeasible starts to zero, with a smaller model.
    start_idx = []
    for i in batch_list:
        for m in machine_list:
            lo = max(0, int(param_data[i]["rho"]), int(ready[m]))
            hi = min(T - 1, int(param_data[i]["eps"])
                     - int(param_data[i]["tau"][m]))
            start_idx.extend((i, m, t) for t in range(lo, hi + 1))
    model.StartIdx = pyo.Set(dimen=3, initialize=start_idx)

    # --- Decision variables ---
    # X[i, m, t] = 1 if batch i starts on machine m at time t (feasible window only)
    model.X = pyo.Var(model.StartIdx, within=pyo.Binary)

    # y[i, m] = 1 if batch i is assigned to machine m
    model.y = pyo.Var(model.Batches, model.Machines, within=pyo.Binary)

    # u[i] = 1 if batch i is outsourced
    model.u = pyo.Var(model.Batches, within=pyo.Binary)

    # Start time bookkeeping (meaningful only when in-house)
    model.S = pyo.Var(model.Batches, within=pyo.NonNegativeIntegers)

    # Convenience indexes, all built in a single pass over StartIdx:
    #   idx_by_batch / idx_by_bm  -- for (F2), (F3), (F7)
    #   covers[(m, t)]            -- the starts that occupy machine m at time t,
    #                                for (F6). Accumulating this forward, one
    #                                start at a time, costs O(sum tau) overall;
    #                                re-scanning StartIdx inside the (F6) rule
    #                                would cost O(|StartIdx| * |machines| * T)
    #                                and dominated model build time at n = 30.
    idx_by_batch = {i: [] for i in batch_list}
    idx_by_bm = {(i, m): [] for i in batch_list for m in machine_list}
    covers = {}
    for idx in start_idx:
        i, m, t0 = idx
        idx_by_batch[i].append(idx)
        idx_by_bm[(i, m)].append(idx)
        for t in range(t0, min(t0 + int(param_data[i]["tau"][m]), T)):
            covers.setdefault((m, t), []).append(idx)

    # --- Constraints ---

    # (F2) Serve every job exactly once: in-house start OR outsourced
    def serve_once(model, i):
        return sum(model.X[idx] for idx in idx_by_batch[i]) + model.u[i] == 1
    model.serve_once = pyo.Constraint(model.Batches, rule=serve_once)

    # (F3) Link y[i, m] = sum_t X[i, m, t]
    def link_y_X(model, i, m):
        return model.y[i, m] == sum(model.X[idx] for idx in idx_by_bm[(i, m)])
    model.link_y_X = pyo.Constraint(model.Batches, model.Machines,
                                    rule=link_y_X)

    # (F6) Capacity: on each machine m, at most one batch processing at time t
    def capacity_constr(model, m, t):
        terms = covers.get((m, t))
        if not terms:
            return pyo.Constraint.Skip
        return sum(model.X[idx] for idx in terms) <= 1
    model.capacity_constr = pyo.Constraint(model.Machines, model.Time,
                                           rule=capacity_constr)

    # (F7) Start-time bookkeeping: S_i = sum t * X (0 when outsourced)
    def start_time_def(model, i):
        return model.S[i] == sum(idx[2] * model.X[idx]
                                 for idx in idx_by_batch[i])
    model.start_time_def = pyo.Constraint(model.Batches, rule=start_time_def)

    # --- (F1) Objective: assignment cost + outsourcing cost ---
    model.obj = pyo.Objective(
        expr=(sum(model.u[i] for i in model.Batches) if objective == "count" else
              sum(model.cost[i, m] * model.y[i, m]
                  for i in model.Batches for m in model.Machines)
              + sum(model.e[i] * model.u[i] for i in model.Batches)),
        sense=pyo.minimize
    )

    return model


def edd_assignment_pms_cost_model(param_data, machines, objective="cost"):
    """Exact zero-release MIP. EDD realizes every feasible machine assignment."""
    batches, machines = _validate_parameters(param_data, machines)
    if objective not in ("cost", "count"):
        raise ValueError("Objective must be cost or count")
    if any(param_data[i]['rho'] != 0 for i in batches):
        raise ValueError("The compact EDD formulation requires zero releases")
    model = pyo.ConcreteModel()
    model.Batches = pyo.Set(initialize=batches)
    model.Machines = pyo.Set(initialize=machines)
    deadlines = sorted({param_data[i]['eps'] for i in batches})
    model.Deadlines = pyo.Set(initialize=deadlines)
    model.y = pyo.Var(model.Batches, model.Machines, within=pyo.Binary)
    model.u = pyo.Var(model.Batches, within=pyo.Binary)
    model.serve_once = pyo.Constraint(model.Batches, rule=lambda mod, i:
        sum(mod.y[i, j] for j in machines) + mod.u[i] == 1)
    model.deadline_prefix = pyo.Constraint(model.Machines, model.Deadlines,
        rule=lambda mod, j, D: sum(param_data[i]['tau'][j] * mod.y[i, j]
                                  for i in batches if param_data[i]['eps'] <= D) <= D)
    expr = sum(model.u[i] for i in batches) if objective == 'count' else (
        sum(param_data[i]['cost'][j] * model.y[i, j] for i in batches for j in machines)
        + sum(param_data[i]['e'] * model.u[i] for i in batches))
    model.obj = pyo.Objective(expr=expr, sense=pyo.minimize)
    return model
