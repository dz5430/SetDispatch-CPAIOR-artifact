# -*- coding: utf-8 -*-
"""
Validation suite for cost_features (COST_SETDISPATCH_DESIGN.md v2, Sec. 6).

What it pins down:

  a. NUMPY / TORCH PARITY to 1e-5 on every feature block and on the masks,
     for states from random legal play (m = 1..5), for the t = 0 states of
     real n = 60 stock rows (zero-release rows with every r_k = 0 and tied
     p_kj / q_j, and perturbed rows), and for states along replayed local
     optima when pms_cost_env exposes extract_trajectory.
  b. NO NaN / inf, including U = only unreleased jobs, every job dead, m = 1,
     a single remaining job, and the terminal state.
  c. SENTINELS: dead job -> cheap_slack -1, best_feas_sav 0, alive count 0;
     pressure 0 on a machine with no alive job; forfeit features 0 when F is
     empty (and nonzero when it is not, so the features are not vacuous).
  d. rank01: ties share average ranks, masked entries are 0, a single element
     is 0.5, distinct values reproduce the argsort rank.
  e. An UNRELEASED BUT ALIVE job has alive count > 0 and dead = 0 (the
     release-gating bug the design review caught) and is not dispatchable.
  f. ENV PARITY: legal_masks() equals PMSCostEnv.legal_masks() and decodes to
     set(env.legal_actions()) on 300 reachable states. pms_cost_env is being
     rewritten in parallel, so it is imported lazily and the test SKIPs with a
     message when the Appendix-A API is not there yet.
  g. Shape / constant consistency, and build_state() timing at n=60, m=5.

Random play here uses its own tiny simulator of the Sec. 1 transitions so the
suite does not depend on pms_cost_env except in (a3) and (f).

Run:  python test_cost_features.py        (also works under pytest)
"""

import ast
import glob
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

import cost_features as cf

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK_GLOB = os.path.join(HERE, "instances_typeA", "*_60_*.csv")
SNAPSHOT = os.path.join(HERE, "outputs", "typeA_60_training_gate",
                        "cluster_snapshot.json")
TOL = 1e-5

# the waiting counterexample of test_pms_cost_env.py
CEX = dict(r=[0, 1], d=[10, 2], tau=[[4, 20], [1, 20]],
           cost=[[2, 7], [2, 7]], e=[10, 10])


# ------------------------------------------------------------------ helpers
def _inst(r, d, tau, cost, e):
    return dict(r=np.asarray(r, dtype=np.int64), d=np.asarray(d, dtype=np.int64),
                tau=np.asarray(tau, dtype=np.int64),
                cost=np.asarray(cost, dtype=np.int64), e=np.asarray(e, dtype=np.int64))


def _random_instance(rng, n, m, zero_release=False, tie_heavy=False):
    if tie_heavy:
        base = [rng.randint(2, 6) for _ in range(n)]
        tau = [[base[i] for _ in range(m)] for i in range(n)]
        cost = [[3 * base[i] for _ in range(m)] for i in range(n)]
    else:
        tau = [[rng.randint(1, 9) for _ in range(m)] for _ in range(n)]
        cost = [[rng.randint(1, 9) for _ in range(m)] for _ in range(n)]
    r = [0 if zero_release else rng.randint(0, 3 * n) for _ in range(n)]
    d = [r[i] + max(tau[i]) + rng.randint(0, 12) for i in range(n)]
    e = [rng.randint(2, 20) for _ in range(n)]
    return _inst(r, d, tau, cost, e)


def _sc(inst):
    return cf.scales(inst["r"], inst["d"], inst["tau"], inst["e"])


def _actions_from_masks(pair, out, wait):
    acts = [("dispatch", int(k), int(j)) for k, j in zip(*np.nonzero(pair))]
    acts += [("outsource", int(k)) for k in np.nonzero(out)[0]]
    if wait:
        acts.append(("wait",))
    return acts


def _play(rng, inst, p_out=0.15):
    """Random legal play through the Sec. 1 transitions; yields (q, U) states."""
    n, m = inst["tau"].shape
    q = np.zeros(m, dtype=np.int64)
    U = set(range(n))
    states = []
    steps = 0
    while U:
        states.append((q.copy(), sorted(U)))
        pair, out, wait = cf.legal_masks(inst["r"], inst["d"], inst["tau"], q, U)
        acts = _actions_from_masks(pair, out, wait)
        non_out = [a for a in acts if a[0] != "outsource"]
        if non_out and rng.random() > p_out:
            a = rng.choice(non_out)
        else:
            a = rng.choice([a for a in acts if a[0] == "outsource"])
        if a[0] == "dispatch":
            _, k, j = a
            q[j] = max(q[j], inst["r"][k]) + inst["tau"][k, j]
            U.discard(k)
        elif a[0] == "outsource":
            U.discard(a[1])
        else:
            t = q.min()
            js = int(np.argmin(q))
            q[js] = t + 1
        steps += 1
        assert steps < 5000, "random play did not terminate"
    return states


def _torch_batch(inst, states, static, sc):
    B = len(states)
    n, m = inst["tau"].shape
    f32 = torch.float32
    unsched = np.zeros((B, n), dtype=np.float32)
    for b, (_, U) in enumerate(states):
        unsched[b, list(U)] = 1.0
    rep = lambda a: torch.tensor(np.repeat(np.asarray(a, np.float32)[None], B, 0))
    return {
        "raw_r": rep(inst["r"]), "raw_d": rep(inst["d"]), "raw_tau": rep(inst["tau"]),
        "raw_cost": rep(inst["cost"]), "raw_e": rep(inst["e"]),
        "raw_q": torch.tensor(np.stack([q for q, _ in states]).astype(np.float32)),
        "unsched": torch.tensor(unsched),
        "job_static": torch.tensor(np.repeat(static[None], B, 0)),
        "time_scale": torch.full((B,), sc["time_scale"], dtype=f32),
        "money_scale": torch.full((B,), sc["money_scale"], dtype=f32),
        "mean_p": torch.full((B,), sc["mean_p"], dtype=f32),
    }


BLOCKS = [("job_x", "job_x"), ("edge_e", "edge_e"), ("mach_u", "mach_u"),
          ("state", "state"), ("out_f", "out_f")]


def _assert_parity(inst, states, label):
    """numpy build_state vs torch materialize_raw_features on the same states.
    Returns the largest absolute deviation seen."""
    sc = _sc(inst)
    static = cf.static_job_features(inst["r"], inst["d"], inst["tau"],
                                    inst["cost"], inst["e"], sc)
    tb = cf.materialize_raw_features(_torch_batch(inst, states, static, sc))
    worst = 0.0
    for b, (q, U) in enumerate(states):
        st = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"],
                            inst["e"], q, U, sc, static=static)
        for np_key, t_key in BLOCKS:
            a = st[np_key]
            bt = tb[t_key][b].cpu().numpy()
            assert a.shape == bt.shape, f"{label}: {np_key} shape {a.shape} vs {bt.shape}"
            assert np.all(np.isfinite(a)) and np.all(np.isfinite(bt)), \
                f"{label}: non-finite in {np_key}"
            dev = float(np.max(np.abs(a - bt))) if a.size else 0.0
            worst = max(worst, dev)
            if dev > TOL:
                idx = np.unravel_index(np.argmax(np.abs(a - bt)), a.shape)
                names = {"job_x": cf.JOB_STATIC_NAMES + cf.JOB_DYN_NAMES,
                         "edge_e": cf.EDGE_NAMES, "mach_u": cf.MACH_NAMES,
                         "state": cf.STATE_NAMES, "out_f": cf.OUT_NAMES}[np_key]
                raise AssertionError(
                    f"{label}: {np_key}[{idx}] ({names[idx[-1]]}) numpy {a[idx]} "
                    f"vs torch {bt[idx]} (dev {dev:.2e}) at state {b}: q={q} U={U}")
        assert np.array_equal(st["pair_mask"], tb["pair_mask"][b].cpu().numpy()), \
            f"{label}: pair_mask differs at state {b}"
        assert np.array_equal(st["out_mask"], tb["out_mask"][b].cpu().numpy()), \
            f"{label}: out_mask differs at state {b}"
        assert st["wait_mask"] == bool(tb["wait_mask"][b]), \
            f"{label}: wait_mask {st['wait_mask']} vs {bool(tb['wait_mask'][b])} at {b}"
        assert st["jstar"] == int(tb["jstar"][b]), f"{label}: jstar differs at {b}"
        assert abs(st["t"] - float(tb["t"][b])) < TOL, f"{label}: t differs at {b}"
    return worst


def _parse_row(row, m):
    I = int(row["I"])
    lit = lambda c: [int(v) for v in ast.literal_eval(str(row[c]))][:I]
    tau = np.array([lit(f"tau_m{j+1}") for j in range(m)]).T
    cost = np.array([lit(f"cost_m{j+1}") for j in range(m)]).T
    return _inst(lit("rho"), lit("eps"), tau, cost, lit("out_cost"))


def _stock_rows(per_mode=30):
    """(inst, release_mode) for zero and perturbed rows across the 60-job files."""
    files = sorted(glob.glob(STOCK_GLOB))
    assert files, f"no stock files match {STOCK_GLOB}"
    take = -(-per_mode // len(files))
    out = {"zero": [], "perturbed": []}
    for f in files:
        df = pd.read_csv(f)
        m = len([c for c in df.columns if c.startswith("tau_m")])
        for mode in out:
            sub = df[df["release_mode"] == mode].head(take)
            for _, row in sub.iterrows():
                if len(out[mode]) < per_mode:
                    out[mode].append(_parse_row(row, m))
    assert len(out["zero"]) == per_mode and len(out["perturbed"]) == per_mode
    return out


# ------------------------------------------------------------ a. parity
def test_parity_random_play():
    rng = random.Random(20260916)
    worst = 0.0
    n_states = 0
    for trial in range(40):
        m = 1 + trial % 5
        n = rng.randint(2, 12)
        inst = _random_instance(rng, n, m, zero_release=(trial % 3 == 0),
                                tie_heavy=(trial % 4 == 0))
        states = _play(rng, inst)
        n_states += len(states)
        worst = max(worst, _assert_parity(inst, states, f"random trial {trial}"))
    # the counterexample, all its reachable states within 6 steps
    inst = _inst(**CEX)
    states = _play(random.Random(1), inst, p_out=0.0)
    worst = max(worst, _assert_parity(inst, states, "CEX"))
    print(f"  random play: {n_states} states, max |numpy - torch| = {worst:.2e}")
    assert worst <= TOL


def test_parity_stock_rows_t0():
    rows = _stock_rows(30)
    worst = 0.0
    for mode, insts in rows.items():
        for i, inst in enumerate(insts):
            n, m = inst["tau"].shape
            if mode == "zero":
                assert np.all(inst["r"] == 0), "zero-release row has a nonzero r"
            states = [(np.zeros(m, dtype=np.int64), list(range(n)))]
            worst = max(worst, _assert_parity(inst, states, f"stock {mode} #{i}"))
    print(f"  stock t=0 rows: 60 states, max |numpy - torch| = {worst:.2e}")
    assert worst <= TOL


def test_parity_replayed_optima():
    try:
        import pms_cost_env
        extract = pms_cost_env.extract_trajectory
        Env = pms_cost_env.PMSCostEnv
    except (ImportError, AttributeError) as ex:
        print(f"  SKIP: pms_cost_env.extract_trajectory not available ({ex})")
        return
    if not os.path.exists(SNAPSHOT):
        print(f"  SKIP: {SNAPSHOT} not present")
        return
    snap = json.load(open(SNAPSHOT))
    by_id = {}
    for entry in snap["index"]:
        by_id[entry["instance_id"]] = entry
    done = 0
    worst = 0.0
    n_states = 0
    for uid, rec in snap["records"]["full"].items():
        obj = rec["objectives"]["cost"]
        if not obj.get("proven_optimal") or uid not in by_id:
            continue
        entry = by_id[uid]
        df = pd.read_csv(os.path.join(HERE, "instances_typeA", entry["file"]))
        row = df.iloc[int(entry["row_index"])]
        m = int(entry["m"])
        inst = _parse_row(row, m)
        env = Env(inst["r"].tolist(), inst["d"].tolist(), inst["tau"].tolist(),
                  inst["cost"].tolist(), inst["e"].tolist())
        records, _ = extract(env, obj["alloc"], obj["starts"])
        states = [(np.asarray(s["q"], dtype=np.int64), sorted(s["unsched"]))
                  for s in records]
        n_states += len(states)
        worst = max(worst, _assert_parity(inst, states, f"replay {uid}"))
        done += 1
        if done == 5:
            break
    assert done == 5, f"only {done} optima replayed"
    print(f"  replayed optima: {n_states} states, max |numpy - torch| = {worst:.2e}")
    assert worst <= TOL


# ---------------------------------------------------------- b. finiteness
def _all_finite(inst, q, U, label):
    sc = _sc(inst)
    st = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                        q, U, sc)
    for key in ("job_x", "edge_e", "mach_u", "state", "out_f"):
        assert np.all(np.isfinite(st[key])), f"{label}: non-finite {key}"
    static = st["job_static"]
    tb = cf.materialize_raw_features(_torch_batch(inst, [(np.asarray(q), U)], static, sc))
    for key in ("job_x", "edge_e", "mach_u", "state", "out_f"):
        assert torch.isfinite(tb[key]).all(), f"{label}: non-finite torch {key}"
    return st


def test_no_nan_inf_degenerate_states():
    # U = only unreleased jobs at t = 0
    inst = _inst(r=[5, 7, 9], d=[20, 20, 20], tau=[[2, 3], [2, 3], [2, 3]],
                 cost=[[1, 2], [1, 2], [1, 2]], e=[9, 9, 9])
    st = _all_finite(inst, [0, 0], [0, 1, 2], "only unreleased")
    assert not st["pair_mask"].any() and st["wait_mask"]
    assert st["state"][cf.STATE_NAMES.index("eligible_frac")] == 0.0
    # all jobs dead (deadlines passed relative to q)
    inst = _inst(r=[0, 0], d=[3, 4], tau=[[2, 2], [2, 2]], cost=[[1, 1], [1, 1]],
                 e=[5, 5])
    st = _all_finite(inst, [10, 12], [0, 1], "all dead, event pending")
    assert st["job_dyn"][:, cf.JOB_DYN_NAMES.index("dead")].tolist() == [1.0, 1.0]
    assert st["wait_mask"], "q_2 > t is an event: waiting toward it stays legal (Sec. 1)"
    assert st["state"][cf.STATE_NAMES.index("dead_frac")] == 1.0
    st = _all_finite(inst, [10, 10], [0, 1], "all dead, no event")
    assert not st["wait_mask"], "wait must be masked when every job is dead and no event"
    assert not st["pair_mask"].any() and st["out_mask"].all()
    # m = 1
    inst = _inst(r=[0, 2], d=[10, 10], tau=[[3], [4]], cost=[[2], [3]], e=[8, 9])
    st = _all_finite(inst, [0], [0, 1], "m=1")
    assert st["jstar"] == 0
    assert np.all(st["edge_e"][:, :, cf.EDGE_NAMES.index("rank_p_over_machines")] == 0.5)
    # single remaining job
    inst = _random_instance(random.Random(3), 6, 3)
    _all_finite(inst, [4, 9, 2], [3], "single remaining")
    # terminal state: no legal action at all
    st = _all_finite(inst, [4, 9, 2], [], "terminal")
    assert not st["pair_mask"].any() and not st["out_mask"].any() and not st["wait_mask"]
    # all-zero cost matrix: machine cost_rate is 0/0 without the max(., EPS)
    # clamp (verification round 1 finding); must be 0.0, never NaN
    inst = _inst(r=[0, 0], d=[9, 9], tau=[[2, 3], [4, 1]], cost=[[0, 0], [0, 0]],
                e=[5, 6])
    st = _all_finite(inst, [0, 0], [0, 1], "all-zero cost matrix")
    M = cf.MACH_NAMES.index("cost_rate")
    assert np.all(st["mach_u"][:, M] == 0.0), "cost_rate must clamp to 0, not NaN"


# ----------------------------------------------------------- c. sentinels
def test_sentinels_dead_job_and_empty_sets():
    # job 1 is dead (window closed on both machines), job 0 alive on M1 only
    inst = _inst(r=[0, 0], d=[10, 3], tau=[[4, 20], [5, 5]], cost=[[2, 7], [1, 1]],
                 e=[10, 10])
    sc = _sc(inst)
    q = [0, 6]
    st = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                        q, [0, 1], sc)
    dyn = st["job_dyn"]
    J = cf.JOB_DYN_NAMES.index
    assert dyn[1, J("cheap_slack")] == -1.0
    assert dyn[1, J("best_feas_sav")] == 0.0
    assert dyn[1, J("alive_frac")] == 0.0
    assert dyn[1, J("dead")] == 1.0 and dyn[0, J("dead")] == 0.0
    assert dyn[0, J("alive_frac")] == 0.5
    assert abs(dyn[0, J("cheap_slack")] - (10 - 4) / sc["time_scale"]) < 1e-6
    # M2 has no alive job: workload, pressure, exclusive load all 0; M1 carries job 0
    M = cf.MACH_NAMES.index
    assert st["mach_u"][1, M("workload")] == 0.0
    assert st["mach_u"][1, M("window_pressure")] == 0.0
    assert st["mach_u"][1, M("exclusive_load")] == 0.0
    assert st["mach_u"][0, M("window_pressure")] > 0.0
    assert abs(st["mach_u"][0, M("exclusive_load")] - 4 / sc["time_scale"]) < 1e-6
    # F empty: job 0 on j* = M1 has slack 6 > 0
    S = cf.STATE_NAMES.index
    for name in ("forfeit_regret_max", "forfeit_regret_sum", "killed_count"):
        assert st["state"][S(name)] == 0.0, name
    # F nonempty: shrink d so that slack_{0, j*} == 0 and M2 is no alternative
    inst2 = _inst(r=[0, 0], d=[4, 3], tau=[[4, 20], [5, 5]], cost=[[2, 7], [1, 1]],
                  e=[10, 10])
    st2 = cf.build_state(inst2["r"], inst2["d"], inst2["tau"], inst2["cost"],
                         inst2["e"], q, [0, 1], _sc(inst2))
    assert st2["pair_mask"][0, 0] and not st2["pair_mask"][0, 1]
    regret = min(10, 1e9) - 2      # no alive alternative -> min(e_k, BIG) - c
    assert abs(st2["state"][S("forfeit_regret_max")] - regret / 10) < 1e-6
    assert abs(st2["state"][S("forfeit_regret_sum")] - regret / 10) < 1e-6
    assert abs(st2["state"][S("killed_count")] - 1 / 2) < 1e-6
    # ATC / sav-ATC are 0 everywhere when no pair is alive
    st3 = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                         [20, 20], [0, 1], sc)
    E = cf.EDGE_NAMES.index
    assert np.all(st3["edge_e"][:, :, E("atc")] == 0.0)
    assert np.all(st3["edge_e"][:, :, E("sav_atc")] == 0.0)
    assert np.all(st3["edge_e"][:, :, E("rank_savings_rate_legal")] == 0.0)
    assert st3["state"][S("wait_horizon")] == 0.0
    assert st3["state"][S("residual_load")] == 0.0


# --------------------------------------------------------------- d. rank01
def test_rank01_properties():
    r = cf.rank01(np.array([3.0, 1.0, 3.0, 2.0]))
    assert np.allclose(r, [(2 + 0.5) / 3, 0.0, (2 + 0.5) / 3, 1 / 3]), r
    r = cf.rank01(np.array([5.0, 5.0, 5.0]))
    assert np.allclose(r, 0.5), "all-tied values must all sit at 0.5"
    r = cf.rank01(np.array([9.0, 4.0, 7.0, 1.0]), mask=np.array([True, False, True, False]))
    assert np.allclose(r, [1.0, 0.0, 0.0, 0.0]), r
    assert cf.rank01(np.array([42.0])).tolist() == [0.5]
    assert cf.rank01(np.array([1.0, 2.0]), mask=np.array([False, True])).tolist() == [0.0, 0.5]
    assert cf.rank01(np.array([1.0, 2.0]), mask=np.array([False, False])).tolist() == [0.0, 0.0]
    rng = np.random.default_rng(0)
    x = rng.permutation(37).astype(np.float64)
    ref = np.argsort(np.argsort(x)) / 36.0
    assert np.allclose(cf.rank01(x), ref), "distinct values must match argsort rank"
    # tolerance merges near-ties; torch mirror agrees
    x = np.array([1.0, 1.0 + 1e-9, 2.0])
    assert np.allclose(cf.rank01(x, tol=1e-6), [0.25, 0.25, 1.0])
    assert np.allclose(cf.rank01(x, tol=0.0), [0.0, 0.5, 1.0])
    xt = torch.tensor(x)
    assert torch.allclose(cf._torch_rank01(xt, tol=1e-6), torch.tensor(cf.rank01(x, tol=1e-6)).double())
    # 2-D: ranks along the last axis, batched tolerance
    x2 = np.array([[2.0, 2.0, 1.0], [1.0, 3.0, 2.0]])
    r2 = cf.rank01(x2)
    assert np.allclose(r2, [[0.75, 0.75, 0.0], [0.0, 1.0, 0.5]])
    t2 = cf._torch_rank01(torch.tensor(x2), tol=torch.tensor([0.0, 0.0]))
    assert np.allclose(t2.numpy(), r2)


# ------------------------------------------- e. unreleased-but-alive jobs
def test_unreleased_alive_job_is_not_dead():
    inst = _inst(**CEX)
    sc = _sc(inst)
    st = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                        [0, 0], [0, 1], sc)
    J = cf.JOB_DYN_NAMES.index
    # B: r=1 > t=0, but max(q_1, 1) + 1 = 2 <= d_B = 2 on M1 -> alive, not dead
    assert st["job_dyn"][1, J("released")] == 0.0
    assert st["job_dyn"][1, J("alive_frac")] == 0.5
    assert st["job_dyn"][1, J("dead")] == 0.0
    assert st["alive"][1, 0] and not st["alive"][1, 1]
    assert not st["pair_mask"][1].any(), "unreleased job must not be dispatchable"
    assert st["pair_mask"][0, 0] and st["out_mask"].all()
    assert st["wait_mask"], "waiting toward B's release must be legal"
    assert st["out_f"][1, cf.OUT_NAMES.index("dead")] == 0.0
    assert abs(st["job_dyn"][1, J("time_to_release")] - 1 / sc["time_scale"]) < 1e-6
    # wait ceiling: T_alive = max(10-4, 2-1) = 6, nxt = 1 -> T_wait = 6
    for q0 in range(0, 6):
        assert cf.legal_masks(inst["r"], inst["d"], inst["tau"], [q0, 0], [0])[2]
    # after the deadline of A on M1 (T_alive = 6) and no event, waiting is masked
    assert not cf.legal_masks(inst["r"], inst["d"], inst["tau"], [6, 6], [0])[2]


def test_unsched_mask_bool_vs_index_coercion():
    """A bool (n,) mask and a collection of integer job indices must not be
    confused (verification round 1 finding): a Python bool list is a MASK
    (never job indices 0/1), and a float 0/1 vector is refused rather than
    silently read as indices, since True/1.0 == 1 would otherwise select job 1
    instead of "job 1 unscheduled"."""
    # bool list/array: a mask, positions True are unscheduled
    assert cf.unsched_mask([True, False, True], 3).tolist() == [True, False, True]
    assert cf.unsched_mask(np.array([True, False, True]), 3).tolist() == \
        [True, False, True]
    # int indices: the SET of unscheduled job numbers, any order/container
    assert cf.unsched_mask([0, 2], 3).tolist() == [True, False, True]
    assert cf.unsched_mask({0, 2}, 3).tolist() == [True, False, True]
    assert cf.unsched_mask((0, 2), 3).tolist() == [True, False, True]
    # a float 0/1 vector is refused, not silently reinterpreted as indices
    refused = False
    try:
        cf.unsched_mask(np.array([1.0, 0.0, 1.0], dtype=np.float32), 3)
    except AssertionError as ex:
        refused = "unsched must be" in str(ex)
    assert refused, "float 0/1 mask must be refused, not read as indices"
    # empty is the empty mask regardless of dtype
    assert cf.unsched_mask([], 3).tolist() == [False, False, False]
    assert cf.unsched_mask(set(), 3).tolist() == [False, False, False]


def test_legal_masks_wait_rule():
    r, d, tau = [0, 0], [10, 10], [[4, 20], [1, 20]]
    # both machines free at 0, all released, alive on M1: T_alive = 9 -> wait legal
    assert cf.legal_masks(r, d, tau, [0, 0], [0, 1])[2]
    # t = 9: t + 1 = 10 > T_alive = 9 and no event -> masked
    assert not cf.legal_masks(r, d, tau, [9, 9], [0, 1])[2]
    # t = 9 but M2 frees at 30: nxt = 30 defines T_wait -> legal
    assert cf.legal_masks(r, d, tau, [9, 30], [0, 1])[2]
    # U empty -> nothing legal even with q_j > t
    pair, out, wait = cf.legal_masks(r, d, tau, [9, 30], [])
    assert not pair.any() and not out.any() and not wait


# ------------------------------------------------------------ f. env parity
def test_env_parity_legal_masks():
    try:
        import pms_cost_env
        Env = pms_cost_env.PMSCostEnv
    except ImportError as ex:
        print(f"  SKIP: pms_cost_env not importable ({ex})")
        return
    probe = Env(**{"rho": CEX["r"], "eps": CEX["d"], "tau": CEX["tau"],
                   "cost": CEX["cost"], "out_cost": CEX["e"]})
    if not hasattr(probe, "legal_masks") or not hasattr(probe, "is_legal"):
        print("  SKIP: PMSCostEnv has no legal_masks()/is_legal() yet (Appendix-A API pending)")
        return
    rng = random.Random(99)
    checked = 0
    while checked < 300:
        m = rng.randint(1, 5)
        inst = _random_instance(rng, rng.randint(2, 10), m,
                                zero_release=(checked % 2 == 0))
        env = Env(inst["r"].tolist(), inst["d"].tolist(), inst["tau"].tolist(),
                  inst["cost"].tolist(), inst["e"].tolist())
        while not env.is_done() and checked < 300:
            pair, out, wait = cf.legal_masks(inst["r"], inst["d"], inst["tau"],
                                             np.asarray(env.q), set(env.unscheduled))
            e_pair, e_out, e_wait = env.legal_masks()
            assert np.array_equal(pair, np.asarray(e_pair, dtype=bool)), \
                f"pair_mask differs from env at q={env.q} U={sorted(env.unscheduled)}"
            assert np.array_equal(out, np.asarray(e_out, dtype=bool)), "out_mask differs"
            assert wait == bool(e_wait), \
                f"wait_mask {wait} vs env {e_wait} at q={env.q} U={sorted(env.unscheduled)}"
            decoded = set(_actions_from_masks(pair, out, wait))
            legal = set(env.legal_actions())
            assert decoded == legal, f"decode {decoded ^ legal} at q={env.q}"
            acts = env.legal_actions()
            non_out = [a for a in acts if a[0] != "outsource"]
            env.step(rng.choice(non_out) if non_out and rng.random() > 0.15
                     else rng.choice(acts))
            checked += 1
    print(f"  env parity: {checked} reachable states agree")


# -------------------------------------------------- g. shapes and timing
def test_shapes_and_constants():
    assert len(cf.JOB_STATIC_NAMES) == cf.N_JOB_STATIC == 14
    slack = cf.FEATURE_VERSION == 'v3slack'
    assert len(cf.JOB_DYN_NAMES) == cf.N_JOB_DYN == 7 + 3*slack
    assert cf.N_JOB == cf.N_JOB_STATIC + cf.N_JOB_DYN == 21 + 3*slack
    assert len(cf.EDGE_NAMES) == cf.N_EDGE == 16
    assert len(cf.MACH_NAMES) == cf.N_MACH == 15 + 8*slack
    assert len(cf.STATE_NAMES) == cf.N_STATE == 15 + 11*slack
    assert len(cf.OUT_NAMES) == cf.N_OUT == 8
    assert cf.ATC_K == 2.0
    for names in (cf.JOB_STATIC_NAMES, cf.JOB_DYN_NAMES, cf.EDGE_NAMES,
                  cf.MACH_NAMES, cf.STATE_NAMES, cf.OUT_NAMES):
        assert len(set(names)) == len(names), "duplicate column name"
    inst = _random_instance(random.Random(5), 9, 3)
    sc = _sc(inst)
    st = cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                        [0, 0, 0], list(range(9)), sc)
    assert st["job_x"].shape == (9, cf.N_JOB) and st["job_x"].dtype == np.float32
    assert st["edge_e"].shape == (9, 3, cf.N_EDGE)
    assert st["mach_u"].shape == (3, cf.N_MACH)
    assert st["state"].shape == (cf.N_STATE,)
    assert st["out_f"].shape == (9, cf.N_OUT)
    assert st["pair_mask"].shape == (9, 3) and st["out_mask"].shape == (9,)
    # the standalone block functions agree with build_state
    args = (inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"], [0, 0, 0],
            list(range(9)), sc)
    assert np.array_equal(cf.dynamic_job_features(*args), st["job_dyn"])
    assert np.array_equal(cf.edge_features(*args), st["edge_e"])
    assert np.array_equal(cf.machine_features(*args), st["mach_u"])
    assert np.array_equal(cf.state_features(*args), st["state"])
    assert np.array_equal(cf.outsource_features(*args), st["out_f"])
    assert np.array_equal(cf.alive_matrix(inst["r"], inst["d"], inst["tau"],
                                          [0, 0, 0], list(range(9))), st["alive"])
    # scales
    assert sc["time_scale"] >= inst["d"].max() and sc["money_scale"] >= inst["e"].max()
    assert abs(sc["mean_p"] - inst["tau"].mean()) < 1e-12


def test_build_state_timing_n60_m5():
    f = sorted(glob.glob(os.path.join(HERE, "instances_typeA", "*5m_60_*.csv")))[0]
    df = pd.read_csv(f)
    inst = _parse_row(df[df["release_mode"] == "perturbed"].iloc[0], 5)
    assert inst["tau"].shape == (60, 5)
    sc = _sc(inst)
    rng = random.Random(0)
    states = _play(rng, inst, p_out=0.05)
    mid = states[len(states) // 3]
    static = cf.static_job_features(inst["r"], inst["d"], inst["tau"], inst["cost"],
                                    inst["e"], sc)
    for _ in range(5):
        cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                       mid[0], mid[1], sc, static=static)
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps):
        cf.build_state(inst["r"], inst["d"], inst["tau"], inst["cost"], inst["e"],
                       mid[0], mid[1], sc, static=static)
    per = (time.perf_counter() - t0) / reps * 1e3
    print(f"  build_state n=60 m=5 (|U|={len(mid[1])}): {per:.3f} ms per call")
    assert per < 5.0, f"build_state too slow: {per:.2f} ms"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as ex:
            failed += 1
            print(f"FAIL  {fn.__name__}: {ex}")
        except Exception as ex:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(ex).__name__}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
