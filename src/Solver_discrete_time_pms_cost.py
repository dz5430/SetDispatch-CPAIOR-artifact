# -*- coding: utf-8 -*-
"""
Solve the cost-objective PMS model (hard deadlines + outsourcing) over
instances in a CSV file. Mirrors Cluster_solver_discrete_time_pms.py.

Assumes columns:
    I, rho, eps, tau_m1..tau_mK, cost_m1..cost_mK, out_cost
(eps = hard deadline dbar_i)

Outputs added to the CSV:
- machine_alloc_pms : per-job assignment vector (1..K in-house, 0 = OUTSOURCED)
- start_times       : per-job start times (-1 for outsourced jobs)
- rank_vec_mk / start_times_mk : per-machine order and start times
- total_cost_pms    : objective value
- inhouse_cost_pms / outsource_cost_pms / n_outsourced
- cost_ratio_pms    : total_cost / sum(out_cost)  (all-outsourced normalization)
- solve_time_pms, mip_gap

Solver: tries gurobi_direct, then gurobi, then appsi_highs, then cbc/glpk --
same model either way. gurobi_direct is preferred because it builds the model
in process: no LP file write and no subprocess spawn per instance, which
matters when the pilot grid needs thousands of proven-optimal solves and when
build time must be reported separately from solve time.

Importable API (added Sept 2026 for the Stage-1 pilot; the __main__ block
below is unchanged in behaviour):
    get_solver(...)          -> a configured Pyomo solver object
    build_param_data(...)    -> the param_data dict the model constructor wants
    solve_cost_instance(...) -> solve ONE in-memory instance, returns a dict
                                with cost breakdown, allocation, LB/UB,
                                proven-optimality flag, and build/solve times
                                kept separate
    solve_csv(...)           -> the batch routine used by __main__
"""

import ast
import re
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from Parallel_machine_cost_discrete_time import time_indexed_pms_cost_model

# ------------------------------------------------------------
# Config (script mode)
# ------------------------------------------------------------
IN_NAME = "Cost_instances_2m_15_S2_smoke.csv"
OUT_NAME = IN_NAME.replace(".csv", "_solved.csv")
TIME_LIMIT = 300  # seconds per instance

# name -> (time-limit option, thread option or None)
_SOLVER_OPTS = {
    "gurobi_direct": ("TimeLimit", "Threads"),
    "gurobi": ("TimeLimit", "Threads"),
    "appsi_highs": ("time_limit", "threads"),
    "cbc": ("seconds", "threads"),
    "glpk": ("tmlim", None),
}


def get_solver(name=None, time_limit=TIME_LIMIT, threads=None, verbose=True):
    """Return a configured solver. `name=None` walks the preference order.
    `threads=1` pins single-threaded solves (honest per-instance latency and
    safe for process-level parallelism)."""
    if name is not None and name not in _SOLVER_OPTS:
        raise ValueError(f"Unsupported solver: {name}")
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("Time limit must be finite and positive, or None for unlimited")
    if threads is not None and (int(threads) != threads or threads < 1):
        raise ValueError("Threads must be a positive integer")
    candidates = [name] if name else list(_SOLVER_OPTS)
    for nm in candidates:
        tl_opt, th_opt = _SOLVER_OPTS[nm]
        try:
            s = pyo.SolverFactory(nm)
            if s is None or not s.available(exception_flag=False):
                continue
        except Exception:
            continue
        try:
            if time_limit is not None:
                s.options[tl_opt] = time_limit
        except Exception:
            pass
        if threads is not None and th_opt is not None:
            try:
                s.options[th_opt] = threads
            except Exception:
                pass
        if nm in ("gurobi", "gurobi_direct"):
            s.options["MIPGap"] = 0.0
            s.options["MIPGapAbs"] = 0.0
            s.options["Seed"] = 0
        elif nm == "appsi_highs":
            s.options["mip_rel_gap"] = 0.0
            s.options["mip_abs_gap"] = 0.0
        if verbose:
            print(f"Using solver: {nm}")
        s._pms_name = nm
        return s
    raise RuntimeError("No MIP solver available "
                       "(tried gurobi_direct/gurobi/highs/cbc/glpk)")


def build_param_data(rho, eps, tau_im, cost_im, out_cost, machines):
    """batch ids follow the legacy convention: A,B,C,... for I <= 26."""
    from pms_cost_validation import validate_inputs
    validate_inputs(rho, eps, tau_im, cost_im, out_cost)
    if len(machines) != len(tau_im[0]) or len(set(machines)) != len(machines):
        raise ValueError("Machine labels must match the data")
    I = len(rho)
    batch_ids = [chr(65 + i) if I <= 26 else f"J{i+1}" for i in range(I)]
    param_data = {}
    for i, b in enumerate(batch_ids):
        param_data[b] = {
            "rho": int(rho[i]),
            "eps": int(eps[i]),
            "tau": {machines[k]: int(tau_im[i][k])
                    for k in range(len(machines))},
            "cost": {machines[k]: int(cost_im[i][k])
                     for k in range(len(machines))},
            "e": int(out_cost[i]),
        }
    return param_data, batch_ids


def solve_cost_instance(rho, eps, tau_im, cost_im, out_cost,
                        machines=None, solver=None, time_limit=TIME_LIMIT,
                        threads=1, objective="cost", formulation="time_indexed",
                        initial_solution=None, logfile=None, machine_ready=None):
    """Solve and independently validate one instance; retain bounds on timeout.

    objective='count' is a separate physical-pressure diagnostic. total_cost
    still records the schedule's actual economic cost; lb/ub concern objective.
    formulation='auto' selects exact EDD assignment only when all releases are zero.
    """
    from pms_cost_solver_core import solve_core
    return solve_core(rho, eps, tau_im, cost_im, out_cost, machines=machines,
                      solver=solver, time_limit=time_limit, threads=threads,
                      objective=objective, formulation=formulation,
                      solver_factory=get_solver,initial_solution=initial_solution,logfile=logfile,
                      machine_ready=machine_ready)


def solve_residual(env_snapshot, time_limit=60, threads=1, solver=None):
    """Solve exactly the unscheduled residual, preserving each machine's ready time.

    Accept a live PMSCostEnv or {inst: env input arrays, snapshot: env.snapshot()}.
    Assignment/start maps use original zero-based job IDs; costs exclude the prefix.
    A timed-out incumbent remains marked unproven and must not become an expert label.
    """
    from pms_cost_env import PMSCostEnv
    if isinstance(env_snapshot, PMSCostEnv):
        env=env_snapshot
    else:
        env=PMSCostEnv(**env_snapshot['inst'])
        env.restore(env_snapshot['snapshot'])
    jobs=sorted(env.unscheduled)
    if not jobs:
        return dict(proven_optimal=True,total_cost=0,lb=0,ub=0,alloc=[],starts=[],
                    alloc_map={},starts_map={},remaining=[],build_time=0.0,solve_time=0.0)
    machines=[f'M{j+1}' for j in range(env.m)]
    result=solve_cost_instance([env.rho[k] for k in jobs],[env.eps[k] for k in jobs],
        [env.tau[k] for k in jobs],[env.cost[k] for k in jobs],[env.out_cost[k] for k in jobs],
        machines=machines,solver=solver,time_limit=time_limit,threads=threads,
        formulation='time_indexed',machine_ready=dict(zip(machines,env.q)))
    result.update(remaining=jobs,alloc_map=dict(zip(jobs,result['alloc'])),
                  starts_map=dict(zip(jobs,result['starts'])))
    return result


def read_instance_rows(df):
    """Parse the list-valued CSV columns into plain Python lists."""
    tau_cols = sorted([c for c in df.columns if re.fullmatch(r"tau_m[1-9][0-9]*", c)],
                      key=lambda x: int(x.split("_m")[1]))
    cost_cols = sorted([c for c in df.columns if re.fullmatch(r"cost_m[1-9][0-9]*", c)],
                       key=lambda x: int(x.split("_m")[1]))
    if ([c.removeprefix("tau_m") for c in tau_cols] !=
            [c.removeprefix("cost_m") for c in cost_cols] or not tau_cols):
        raise ValueError("Processing-time and cost machine columns must match")
    if tau_cols != [f"tau_m{k+1}" for k in range(len(tau_cols))]:
        raise ValueError("Machine columns must be consecutive, starting at 1")
    rows = []
    for _, row in df.iterrows():
        I = int(row["I"])
        if I < 1 or I != row["I"]:
            raise ValueError("I must be a positive integer")
        values = {k: ast.literal_eval(row[k]) if isinstance(row[k], str) else row[k]
                  for k in ['rho', 'eps', 'out_cost'] + tau_cols + cost_cols}
        if any(len(v) != I for v in values.values()):
            raise ValueError("Every job vector must contain exactly I entries")
        if "m" in row and int(row["m"]) != len(tau_cols):
            raise ValueError("Machine metadata does not match the machine columns")
        parsed = dict(
            rho=values["rho"],
            eps=values["eps"],
            tau_im=[list(x) for x in zip(*[values[c]
                                           for c in tau_cols])],
            cost_im=[list(x) for x in zip(*[values[c]
                                            for c in cost_cols])],
            out_cost=values["out_cost"],
        )
        from pms_cost_validation import validate_inputs
        validate_inputs(parsed['rho'], parsed['eps'], parsed['tau_im'], parsed['cost_im'], parsed['out_cost'])
        rows.append(parsed)
    return rows, len(tau_cols)


def solve_csv(in_name=IN_NAME, out_name=None, time_limit=TIME_LIMIT,
              solver_name=None, threads=1, objective="cost", formulation="time_indexed"):
    """Solve a CSV with one result record per input, retaining proof/status fields."""
    import os
    from pathlib import Path
    in_name = str(in_name)
    out_name = str(out_name or str(Path(in_name).with_name(Path(in_name).stem + "_solved.csv")))
    df = pd.read_csv(in_name, dtype={"seed": str})
    inputs, m = read_instance_rows(df)
    threads = 1 if threads is None else threads
    solver = get_solver(solver_name, time_limit=time_limit, threads=threads)
    outputs = []
    for index, inst in enumerate(inputs):
        try:
            result = solve_cost_instance(**inst, solver=solver, time_limit=time_limit,
                                        threads=threads, objective=objective, formulation=formulation)
            flat = dict(machine_alloc_pms=str(result['alloc']), start_times=str(result['starts']),
                        total_cost_pms=result['total_cost'], inhouse_cost_pms=result['inhouse_cost'],
                        outsource_cost_pms=result['outsource_cost'], n_outsourced=result['n_outsourced'],
                        cost_ratio_pms=result['cost_ratio'], solve_time_pms=result['solve_time'],
                        build_time_pms=result['build_time'], mip_gap=result['gap_pct'],
                        lower_bound=result['lb'], upper_bound=result['ub'],
                        proven_optimal=result['proven_optimal'], termination=result['termination'],
                        has_solver_incumbent=result['has_solver_incumbent'],
                        incumbent_source=result['incumbent_source'], solve_objective=objective,
                        solved_formulation=result['formulation'], solve_error='')
            for j in range(m):
                ordered=sorted((i for i,a in enumerate(result['alloc']) if a==j+1),
                               key=lambda i: (result['starts'][i],i))
                flat[f'rank_vec_m{j+1}']=str([i+1 for i in ordered])
                flat[f'start_times_m{j+1}']=str([result['starts'][i] for i in ordered])
            print(f"{index+1}/{len(inputs)} {result['termination']}: LB={result['lb']} UB={result['ub']}",flush=True)
        except Exception as exc:
            flat=dict(termination='solver_error',proven_optimal=False,has_solver_incumbent=False,
                      solve_objective=objective,solve_error=f'{type(exc).__name__}: {exc}')
            print(f"ERROR {index+1}/{len(inputs)}: {exc}",flush=True)
        outputs.append(flat)
    result_df=pd.DataFrame(outputs)
    # Re-solving a previously solved CSV replaces result columns rather than duplicating them.
    df=df.drop(columns=[col for col in result_df if col in df])
    combined=pd.concat([df.reset_index(drop=True),result_df],axis=1)
    temp=out_name+f'.{os.getpid()}.tmp'
    combined.to_csv(temp,index=False)
    os.replace(temp,out_name)
    return out_name


if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',nargs='?',default=IN_NAME)
    ap.add_argument('--output')
    ap.add_argument('--time-limit',type=float,default=TIME_LIMIT)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--solver',choices=list(_SOLVER_OPTS))
    ap.add_argument('--objective',choices=['cost','count'],default='cost')
    ap.add_argument('--formulation',choices=['time_indexed','edd_assignment','auto'],default='time_indexed')
    args=ap.parse_args()
    output=solve_csv(args.input,args.output,args.time_limit,args.solver,args.threads,args.objective,args.formulation)
    results=pd.read_csv(output)
    raise SystemExit(1 if (results.termination=='solver_error').any() else 0)
