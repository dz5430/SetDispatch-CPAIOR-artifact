# -*- coding: utf-8 -*-
"""
Loaders for the locally available proven optima, in the `inst` layout that
PMSCostEnv / Stage2_policies consume: dict(rho, eps, tau, cost, out_cost) with
tau/cost as per-job rows over machines.

Two sources:
  * `load_local_optima_60`: the 1,199 proven n=60 cost optima (m = 2..5,
    bands loose/mid/tight, release modes zero/perturbed, Gurobi time-indexed)
    from outputs/typeA_60_training_gate/cluster_snapshot.json, joined to the
    instance rows in instances_typeA/<file>.
  * `load_stage1_optima`: the 2,160 proven m=2 optima at n=15/30 of
    Stage1_pilot_instances.csv.

BOTH ARE EVALUATION OPTIMA. They are for replay, feature and smoke tests and
for the exact-replay audit; they are never to be used for training (the
training stock is being produced on Della, COST_SETDISPATCH_DESIGN.md Sec.10).

Every record: {instance_id, m, band, release_mode, formulation, inst, alloc,
starts, cost}. alloc uses 1..m in-house / 0 outsourced; starts is -1 for
outsourced jobs; cost is the stored proven optimum as an int.
"""

import ast
import json
import os
import random

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_60 = os.path.join(HERE, "outputs", "typeA_60_training_gate",
                           "cluster_snapshot.json")
INSTANCE_DIR_60 = os.path.join(HERE, "instances_typeA")
STAGE1_CSV = os.path.join(HERE, "Stage1_pilot_instances.csv")


def _lit(v):
    """CSV list columns are python-list strings; JSON already holds lists."""
    return list(ast.literal_eval(v)) if isinstance(v, str) else list(v)


def _row_to_inst(row, m, n=None):
    """One instance CSV row (columns rho, eps, tau_m1.., cost_m1.., out_cost)
    -> the env layout. `n` truncates padded vectors (Stage-1 rows)."""
    rho = [int(v) for v in _lit(row["rho"])]
    n = len(rho) if n is None else int(n)
    cut = lambda c: [int(v) for v in _lit(row[c])[:n]]
    rho = rho[:n]
    eps = cut("eps")
    out_cost = cut("out_cost")
    tau_cols = [cut(f"tau_m{j+1}") for j in range(m)]
    cost_cols = [cut(f"cost_m{j+1}") for j in range(m)]
    tau = [list(x) for x in zip(*tau_cols)]
    cost = [list(x) for x in zip(*cost_cols)]
    assert len(eps) == len(out_cost) == len(tau) == len(cost) == n, \
        "instance row has ragged job vectors"
    return dict(rho=rho, eps=eps, tau=tau, cost=cost, out_cost=out_cost)


def load_local_optima_60(limit=None, only_proven=True):
    """Records for the n=60 local optima, in snapshot index order. With
    only_proven=False the single unproven (time-limit) row is included with
    its incumbent; callers must then check `proven` themselves."""
    with open(SNAPSHOT_60, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    full = snap["records"]["full"]
    frames = {}
    out = []
    for entry in snap["index"]:
        uid = entry["instance_id"]
        rec = full[uid]
        obj = rec["objectives"]["cost"]
        proven = bool(obj["proven_optimal"])
        if only_proven and not proven:
            continue
        fname = entry["file"]
        if fname not in frames:
            frames[fname] = pd.read_csv(os.path.join(INSTANCE_DIR_60, fname))
        row = frames[fname].iloc[int(entry["row_index"])]
        m = int(entry["m"])
        assert str(row["instance_id"]) == uid, \
            f"snapshot index / instance file mismatch at {uid}"
        inst = _row_to_inst(row, m)
        alloc = [int(a) for a in _lit(obj["alloc"])]
        starts = [int(s) for s in _lit(obj["starts"])]
        assert len(alloc) == len(starts) == len(inst["rho"]), \
            f"{uid}: solution length != n"
        out.append(dict(instance_id=uid, m=m, band=entry["band"],
                        release_mode=entry["release_mode"],
                        formulation=obj["formulation"], proven=proven,
                        inst=inst, alloc=alloc, starts=starts,
                        cost=int(obj["total_cost"])))
        if limit is not None and len(out) >= limit:
            break
    return out


def load_stage1_optima(limit=None, seed=None):
    """Records for the Stage-1 pilot optima (m = 2, n = 15/30). With `seed`
    the rows are shuffled reproducibly before `limit` is applied, so a small
    sample spreads across cells instead of taking the first rows."""
    df = pd.read_csv(STAGE1_CSV)
    df = df[df["proven_optimal"].astype(bool)]
    m = len([c for c in df.columns if str(c).startswith("tau_m")])
    order = list(range(len(df)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    out = []
    for i in order:
        row = df.iloc[i]
        n = int(row["n"])
        inst = _row_to_inst(row, m, n=n)
        alloc = [int(a) for a in _lit(row["opt_alloc"])[:n]]
        starts = [int(s) for s in _lit(row["opt_starts"])[:n]]
        uid = (f"S1_{row['cost_basis']}_{row['scenario']}_{row['theta_type']}"
               f"_n{n}_{row['band']}_seed{int(row['seed'])}")
        out.append(dict(instance_id=uid, m=m, band=row["band"],
                        release_mode=None, formulation="time_indexed",
                        proven=True, inst=inst, alloc=alloc, starts=starts,
                        cost=int(round(float(row["opt_cost"])))))
        if limit is not None and len(out) >= limit:
            break
    return out
