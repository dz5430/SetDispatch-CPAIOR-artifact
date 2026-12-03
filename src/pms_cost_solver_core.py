"""Audited solve/extraction path for both exact scheduling formulations."""
import math
import time
import numpy as np
import pyomo.environ as pyo

from Parallel_machine_cost_discrete_time import (time_indexed_pms_cost_model,
                                                edd_assignment_pms_cost_model)
from pms_cost_validation import validate_inputs, validate_solution, integer_lower_bound
from feasibility_bound import capacity_lb


def check_start_bookkeeping(raw_s, expected_s, raw_sum, rounding_budget, job):
    """Check S=sum(t*X) without confusing rounded X with the raw solution.

    Binary extraction is checked separately. Multiplying its small rounding
    errors by t can amplify them; the triangle inequality gives the exact
    permitted change in this redundant bookkeeping value. The resulting
    integer schedule still passes the independent feasibility validator.
    """
    if (not all(math.isfinite(v) for v in (raw_s, raw_sum, rounding_budget))
            or rounding_budget < 0
            or abs(raw_s-raw_sum) > 1e-4
            or abs(raw_s-expected_s) > rounding_budget+1e-4):
        raise RuntimeError(f"Start-time bookkeeping violated for {job}: "
                           f"S={raw_s}, selected={expected_s}, "
                           f"raw_sum={raw_sum}, rounding_budget={rounding_budget}")
    return abs(raw_s-expected_s)


def solve_core(rho, eps, tau_im, cost_im, out_cost, *, machines=None, solver=None,
               time_limit=300, threads=1, objective="cost", formulation="time_indexed",
               solver_factory=None, initial_solution=None, logfile=None, machine_ready=None):
    r, d, p, c, e = validate_inputs(rho, eps, tau_im, cost_im, out_cost)
    n, m = p.shape
    if objective not in ("cost", "count"):
        raise ValueError("Objective must be cost or count")
    if formulation == "auto":
        formulation = "edd_assignment" if np.all(r == 0) and machine_ready is None else "time_indexed"
    if formulation not in ("time_indexed", "edd_assignment"):
        raise ValueError("Unknown formulation")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("Time limit must be finite and positive, or None for unlimited")
    if int(threads) != threads or threads < 1:
        raise ValueError("Threads must be a positive integer")
    machines = list(machines) if machines is not None else [f"M{k+1}" for k in range(m)]
    if len(machines) != m or len(set(machines)) != m:
        raise ValueError("Machine labels must be unique and match the data")
    ready = dict.fromkeys(machines, 0) if machine_ready is None else dict(machine_ready)
    if set(ready) != set(machines) or any(int(v) != v or v < 0 for v in ready.values()):
        raise ValueError("machine_ready must give a nonnegative integer for every machine")
    if formulation != "time_indexed" and any(ready.values()):
        raise ValueError("Residual machine readiness requires the time-indexed model")
    batch_ids = [chr(65+i) if n <= 26 else f"J{i+1}" for i in range(n)]
    data = {b: dict(rho=int(r[i]), eps=int(d[i]), e=int(e[i]),
                   tau={mm:int(p[i,j]) for j,mm in enumerate(machines)},
                   cost={mm:int(c[i,j]) for j,mm in enumerate(machines)})
            for i,b in enumerate(batch_ids)}
    t0 = time.perf_counter()
    model = (edd_assignment_pms_cost_model(data, machines, objective)
             if formulation == "edd_assignment" else
             time_indexed_pms_cost_model(data, int(d.max()), machines, objective, machine_ready=ready))
    build_time = time.perf_counter() - t0
    if initial_solution is not None:
        if formulation != 'time_indexed':
            raise ValueError('Schedule warm starts require the time-indexed formulation')
        validate_solution(r,d,p,c,e,initial_solution['alloc'],initial_solution['starts'])
        if any(a and s < ready[machines[a-1]] for a,s in zip(initial_solution['alloc'],initial_solution['starts'])):
            raise ValueError('Warm start precedes machine readiness')
        for var in model.X.values():
            var.set_value(0)
        for i,b in enumerate(batch_ids):
            assignment=int(initial_solution['alloc'][i])
            start=int(initial_solution['starts'][i])
            model.u[b].set_value(int(assignment==0))
            model.S[b].set_value(0 if assignment==0 else start)
            for j,mm in enumerate(machines):
                model.y[b,mm].set_value(int(assignment==j+1))
            if assignment:
                model.X[b,machines[assignment-1],start].set_value(1)
    if solver is None:
        solver = solver_factory(time_limit=time_limit, threads=threads, verbose=False)
    # Ensure caller-supplied reusable solvers also use this call's limits.
    name = getattr(solver, "_pms_name", getattr(solver, "name", "unknown"))
    options = {"gurobi_direct": ("TimeLimit", "Threads"), "gurobi": ("TimeLimit", "Threads"),
               "appsi_highs": ("time_limit", "threads"), "cbc": ("seconds", "threads"),
               "glpk": ("tmlim", None)}
    if name in options:
        tl, th = options[name]
        if time_limit is None:
            solver.options.pop(tl,None)
        else:
            solver.options[tl] = int(math.ceil(time_limit)) if name == "glpk" else time_limit
        if th:
            solver.options[th] = threads
    t0 = time.perf_counter()
    # Prevent Pyomo from trying to load nonexistent values on a timeout.
    solve_options=dict(tee=False,load_solutions=False)
    if initial_solution is not None:
        if name not in ('gurobi','gurobi_direct'):
            raise ValueError('Schedule warm starts are currently supported for Gurobi only')
        solve_options['warmstart']=True
    if logfile is not None:
        solve_options['logfile']=str(logfile)
    results = solver.solve(model, **solve_options)
    solve_time = time.perf_counter() - t0
    term = results.solver.termination_condition
    if term in (pyo.TerminationCondition.infeasible, pyo.TerminationCondition.unbounded,
                pyo.TerminationCondition.infeasibleOrUnbounded, pyo.TerminationCondition.invalidProblem,
                pyo.TerminationCondition.solverFailure, pyo.TerminationCondition.internalSolverError,
                pyo.TerminationCondition.error):
        raise RuntimeError(f"Solver failure on an always-feasible bounded model: {term}")
    try:
        raw_lb = float(results.problem.lower_bound)
    except (TypeError, ValueError, AttributeError):
        raw_lb = None
    if raw_lb is not None and not math.isfinite(raw_lb):
        raw_lb = None
    has_incumbent = len(results.solution) > 0
    max_start_rounding_correction = 0.0
    if has_incumbent:
        model.solutions.load_from(results)
        alloc, starts = [], []
        def binary(var):
            value = pyo.value(var, exception=False)
            if value is None or not math.isfinite(value) or min(abs(value), abs(value-1)) > 1e-5:
                raise RuntimeError("Solver returned a missing/nonbinary decision value")
            return int(value > .5)
        selected_starts = {b: [] for b in batch_ids}
        raw_start_terms = {b: [] for b in batch_ids}
        start_rounding_terms = {b: [] for b in batch_ids}
        if formulation == "time_indexed":
            for idx in model.StartIdx:
                rounded = binary(model.X[idx])
                raw = float(pyo.value(model.X[idx]))
                raw_start_terms[idx[0]].append(idx[2]*raw)
                start_rounding_terms[idx[0]].append(idx[2]*abs(raw-rounded))
                if rounded:
                    selected_starts[idx[0]].append((idx[1], idx[2]))
        for b in batch_ids:
            u = binary(model.u[b])
            assigned = [j for j,mm in enumerate(machines) if binary(model.y[b,mm])]
            if u + len(assigned) != 1:
                raise RuntimeError(f"Exactly-once service violated for {b}")
            alloc.append(0 if u else assigned[0]+1)
            if formulation == "time_indexed":
                selected = selected_starts[b]
                if u and selected or not u and (len(selected) != 1 or selected[0][0] != machines[assigned[0]]):
                    raise RuntimeError(f"Start/assignment linking violated for {b}")
                starts.append(-1 if u else int(selected[0][1]))
                expected_s = 0 if u else starts[-1]
                correction = check_start_bookkeeping(
                    float(pyo.value(model.S[b])), expected_s,
                    math.fsum(raw_start_terms[b]), math.fsum(start_rounding_terms[b]), b)
                max_start_rounding_correction = max(max_start_rounding_correction, correction)
            else:
                starts.append(-1)
        if formulation == "edd_assignment":
            for j in range(m):
                end = 0
                for i in sorted((i for i in range(n) if alloc[i] == j+1), key=lambda i: (d[i], i)):
                    starts[i] = end
                    end += int(p[i,j])
        source = "solver"
    else:
        if term == pyo.TerminationCondition.optimal:
            raise RuntimeError("Solver reported optimality without returning an incumbent")
        alloc, starts, source = [0]*n, [-1]*n, "all_outsourced_fallback"
    checked = validate_solution(r, d, p, c, e, alloc, starts)
    if any(a and s < ready[machines[a-1]] for a,s in zip(alloc,starts)):
        raise RuntimeError('Residual schedule precedes machine readiness')
    value = checked["total_cost"] if objective == "cost" else checked["n_outsourced"]
    if has_incumbent and abs(float(pyo.value(model.obj)) - value) > 1e-4:
        raise RuntimeError("Extracted schedule objective disagrees with solver objective")
    basic_lb = int(np.minimum(e, c.min(axis=1)).sum()) if objective == "cost" else capacity_lb(r,d,p)
    lb = integer_lower_bound(raw_lb, basic_lb)
    if lb > value:
        raise RuntimeError(f"Lower bound {lb} exceeds validated objective {value}")
    proven = lb == value
    gap = (value-lb) / max(abs(value), 1)
    jobs = {mm: [batch_ids[i] for i in sorted(range(n), key=lambda i: (starts[i],i)) if alloc[i] == j+1]
            for j,mm in enumerate(machines)}
    return dict(termination=str(term), solver_status=str(results.solver.status),
                proven_optimal=proven, lb=lb, ub=value, raw_solver_lb=raw_lb,
                gap_pct=100*gap, gap_fraction=gap, objective=objective, objective_value=value,
                formulation=formulation, has_solver_incumbent=has_incumbent, incumbent_source=source,
                max_start_rounding_correction=max_start_rounding_correction,
                warm_start_supplied=initial_solution is not None,
                build_time=build_time, solve_time=solve_time, T=int(d.max()), solver=name,
                time_limit=time_limit, threads=threads, n_variables=model.nvariables(),
                n_constraints=model.nconstraints(), **checked,
                cost_ratio=checked['total_cost']/int(e.sum()) if e.sum()>0 else None,
                alloc=alloc, starts=starts, jobs_on_machine=jobs, batch_ids=batch_ids)
