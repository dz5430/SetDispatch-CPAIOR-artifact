# -*- coding: utf-8 -*-
"""
Step-1 diagnosis of a cost-policy checkpoint: action traces, counterfactual
masks and an oracle-commitment veto, on instances with a proven optimum.

For every instance and every arm the policy is rolled out through PMSCostEnv
(legality asserted by step(), terminal schedule verified) while the proven
optimal plan is tracked beside it. Recorded per instance:

  * cost, gap to optimum, waits, outsourced jobs;
  * per outsourced job: PREMATURE (some machine could still serve it when it
    was outsourced) or FORCED, and for a forced job the action that killed its
    last live machine option: a unit WAIT on that machine (forced_by_wait), a
    dispatch of another job onto it (forced_by_dispatch), or dead already at
    the root (forced_by_init);
  * the first step at which the rollout leaves the optimal plan's reachable
    set ("first break"): wait_kill (a wait makes the remaining planned jobs
    infeasible), dispatch_offplan (planned job sent to another machine),
    dispatch_unplanned (a job the optimum outsources is dispatched -- with
    e_k > c_kj everywhere this always ends up breaking the plan), dispatch_kill
    (planned job, planned machine, but the remaining planned sequence on that
    machine no longer fits), outsource_planned (a job the optimum keeps
    in-house is outsourced). Before the first break the optimal
    cost is still reachable; after it, it is not (not with this plan).

Arms (rollout variants of the SAME checkpoint, no retraining):

  base            argmax over the legal set (what the pilot measured)
  nondelay        WAIT masked whenever a dispatch is legal (non-delay policy)
  out_dead_only   outsourcing masked for jobs some machine can still serve
  nondelay_dead   both masks
  oracle_veto     the optimal plan's in-house set is the commitment I*; an
                  action is vetoed when it breaks the plan (assignment or
                  feasibility of the remaining planned sequences); fallback =
                  next action in the policy's own ranking. Zero CP calls: the
                  oracle plan is its own feasibility certificate. This is the
                  CEILING of a policy + perfect feasibility critic.

Feasibility of a machine's remaining planned jobs is checked by left-shifting
them in planned order and, if that fails, in EDD order (release-aware). Both
are sufficient conditions; a break may therefore be flagged one step early in
rare cases. The counts are otherwise exact.

Policies: --checkpoint <pth> (torch; the pilot's models) or a torch-free
stand-in --policy greedy_cheap (top of its ranking follows Stage2
GreedyCheapFeasible's rule -- dead job, else cheapest legal job on j*, else
wait toward a pending event -- except that with every machine idle and no
pending event it dispatches a job feasible off j* instead of outsourcing;
here for the greedy baseline row and for testing the harness without torch).

Data: --labels-dir <collector CSVs> [--split-csv split_assignment.csv
--split val] (the pilot's held-out families -- the tuning set), or
--local-optima (the 1,199 sealed n=60 evaluation optima; use only for code
checks with --limit, and for the final locked evaluation).

Outputs (in --out): per_instance.csv, per_outsource.csv, summary.md.

Usage
  python diagnose_rollouts.py --checkpoint pooled.pth --labels-dir <dir> \
      --split-csv split_assignment.csv --split val --out outputs/step1_pooled
  python diagnose_rollouts.py --policy greedy_cheap --local-optima --limit 60 \
      --out /tmp/step1_check
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pms_cost_env import DISPATCH, OUTSOURCE, WAIT, WAIT_ACTION, PMSCostEnv  # noqa: E402
from pms_cost_env import PlanDriver, expert_cost  # noqa: E402

ARMS = ("base", "nondelay", "out_dead_only", "nondelay_dead", "oracle_veto")
BREAK_KINDS = ("wait_kill", "dispatch_offplan", "dispatch_unplanned", "dispatch_kill",
               "outsource_planned")


# ----------------------------------------------------------------- data
def _release_mode(instance_id, row=None):
    if row is not None:
        for col in ("release_mode", "release"):
            if col in row and isinstance(row[col], str):
                return row[col]
    s = str(instance_id)
    for tag in ("perturbed", "zero"):
        if f"_{tag}" in s or s.endswith(tag):
            return tag
    return "unknown"


def load_solutions(args):
    """-> list of dict(instance_id, band, m, release_mode, inst, alloc, starts, cost)."""
    if args.local_optima:
        from local_optima import load_local_optima_60
        recs = load_local_optima_60()
        out = [dict(instance_id=r["instance_id"], band=r["band"], m=r["m"],
                    release_mode=r["release_mode"], inst=r["inst"], alloc=r["alloc"],
                    starts=r["starts"], cost=int(r["cost"])) for r in recs]
    else:
        from make_cost_labels import is_proven, row_to_solution
        import glob
        files = sorted(glob.glob(os.path.join(args.labels_dir, "*_optimal.csv"))) or \
            sorted(glob.glob(os.path.join(args.labels_dir, "*.csv")))
        assert files, f"no label CSVs under {args.labels_dir}"
        keep = None
        if args.split_csv:
            sp = pd.read_csv(args.split_csv)
            keep = set(sp.loc[sp["split"] == args.split, "pair_id"].astype(str))
            assert keep, f"split {args.split!r} has no pair_ids in {args.split_csv}"
        out = []
        for f in files:
            df = pd.read_csv(f)
            if len(df) == 0:
                continue
            for _, row in df.iterrows():
                if not is_proven(row):
                    continue
                if keep is not None and str(row["pair_id"]) not in keep:
                    continue
                sol = row_to_solution(row)
                band = str(row["pressure_band"]) if "pressure_band" in row else "unknown"
                out.append(dict(instance_id=sol["instance_id"], band=band, m=sol["m"],
                                release_mode=_release_mode(sol["instance_id"], row),
                                inst=sol["inst"], alloc=sol["alloc"], starts=sol["starts"],
                                cost=sol["expert_cost"]))
    if args.bands:
        out = [r for r in out if r["band"] in args.bands]
    if args.limit:
        rng = np.random.RandomState(args.seed)
        idx = rng.permutation(len(out))[:args.limit]
        out = [out[i] for i in sorted(idx)]
    for r in out:
        env = PMSCostEnv(**r["inst"])
        assert expert_cost(r["alloc"], env.cost, env.out_cost) == r["cost"], \
            f"{r['instance_id']}: stored cost != cost of stored assignment"
    return out


# ------------------------------------------------------------- plan track
class PlanTracker:
    """Tracks whether the optimal plan is still realisable from the rollout's
    state. Uses the plan's semi-active machine order as the reference."""

    def __init__(self, env, alloc, starts):
        n, m = env.n, env.m
        drv = PlanDriver(env, {k: alloc[k] for k in range(n)},
                         {k: starts[k] for k in range(n)},
                         canonical="semi_active", outsource_timing="latest")
        assert drv.valid, "optimal plan inconsistent with the instance"
        target = drv.target
        self.alloc = list(alloc)
        self.order_on = [sorted((k for k in range(n) if alloc[k] == j + 1),
                                key=lambda k: (target[k], k)) for j in range(m)]
        self.inhouse = {k for k in range(n) if alloc[k] > 0}
        self.broken = None          # (step, kind) of the first break
        env.reset()

    def machine_feasible(self, env, j, q_j=None):
        q_j = env.q[j] if q_j is None else q_j
        seq = [k for k in self.order_on[j] if k in env.unscheduled]
        if not seq:
            return True
        for order in (seq, sorted(seq, key=lambda k: (env.eps[k], k))):
            free, ok = q_j, True
            for k in order:
                s = max(free, env.rho[k])
                if s + env.tau[k][j] > env.eps[k]:
                    ok = False
                    break
                free = s + env.tau[k][j]
            if ok:
                return True
        return False

    def consistent(self, env, action):
        """(is_consistent, kind_if_not) without stepping the env."""
        kind = action[0]
        if kind == WAIT:
            js = env.jstar
            return (True, None) if self.machine_feasible(env, js, env.q[js] + 1) \
                else (False, "wait_kill")
        if kind == OUTSOURCE:
            k = action[1]
            if k in self.inhouse:
                return False, "outsource_planned"
            return True, None
        _, k, j = action
        if self.alloc[k] == 0:
            # a job the optimum outsources: since e_k > c_kj on this stock,
            # keeping it in-house together with all of I* would beat the
            # optimum, so it must eventually break I*'s feasibility
            return False, "dispatch_unplanned"
        if self.alloc[k] != j + 1:
            return False, "dispatch_offplan"
        # planned machine: remaining planned jobs on j after k, from k's finish
        finish = max(env.q[j], env.rho[k]) + env.tau[k][j]
        snapshot = env.unscheduled
        env.unscheduled = snapshot - {k}
        try:
            ok = self.machine_feasible(env, j, finish)
        finally:
            env.unscheduled = snapshot
        return (True, None) if ok else (False, "dispatch_kill")


# ------------------------------------------------------------- rankings
def greedy_cheap_ranking(env):
    """Torch-free stand-in. Top element follows Stage2 GreedyCheapFeasible
    (wait_rule='event') up to the edge case in the module docstring; the rest
    is a sensible fallback order for the veto arm."""
    dead = [k for k in sorted(env.unscheduled) if env.is_dead(k)]
    js = env.jstar
    on_js = sorted((k for k in env.eligible if env.can_dispatch(k, js)),
                   key=lambda k: (env.cost[k][js], k))
    others = sorted(((k, j) for k in env.eligible for j in range(env.m)
                     if j != js and env.can_dispatch(k, j)),
                    key=lambda kj: (env.cost[kj[0]][kj[1]], kj))
    rank = [(OUTSOURCE, k) for k in dead]
    rank += [(DISPATCH, k, js) for k in on_js]
    if env.next_event_time() is not None and env.is_legal(WAIT_ACTION):
        rank.append(WAIT_ACTION)
    rank += [(DISPATCH, k, j) for k, j in others]
    rank += [(OUTSOURCE, k) for k in sorted(env.unscheduled) if k not in dead]
    if env.is_legal(WAIT_ACTION) and WAIT_ACTION not in rank:
        rank.append(WAIT_ACTION)
    return rank


class TorchRanker:
    """Batched logits of a checkpoint -> per-env ranked legal actions."""

    def __init__(self, path, device=None):
        import torch
        import cost_features as cf
        from cost_setdispatch_policy import (_feature_batch, _inst_arrays,
                                             flat_legal_mask, index_to_action,
                                             load_checkpoint)
        self.torch, self.cf = torch, cf
        self._fb, self._ia = _feature_batch, _inst_arrays
        self._flm, self._i2a = flat_legal_mask, index_to_action
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_checkpoint(path, self.device)
        self._cache = {}
        self.forced_probabilities = {}

    def prepare(self, key, inst):
        a = self._ia(inst)
        sc = self.cf.scales(a["r"], a["d"], a["tau"], a["e"])
        st = self.cf.static_job_features(a["r"], a["d"], a["tau"], a["cost"], a["e"], sc)
        self._cache[key] = (a, sc, st)

    def rankings(self, keys, envs):
        """keys/envs of ONE (n, m) bucket -> list of ranked legal action lists."""
        feats = []
        for key, env in zip(keys, envs):
            a, sc, st = self._cache[key]
            feats.append(self.cf.build_state(a["r"], a["d"], a["tau"], a["cost"], a["e"],
                                             env.q, env.unscheduled, sc, static=st))
        n, m = envs[0].n, envs[0].m
        with self.torch.no_grad():
            batch = self._fb(feats, self.device)
            if self.model.forced_head:
                logits,forced=self.model(batch,return_forced=True)
                for key,values in zip(keys,forced.float().sigmoid().cpu().numpy()):
                    self.forced_probabilities[key]=values
                logits=logits.float()
            else:
                logits = self.model(batch).float()
            legal = self._flm(batch)
            z = logits.masked_fill(~legal, float("-inf"))
            order = self.torch.argsort(z, dim=1, descending=True).cpu().numpy()
            n_legal = legal.sum(dim=1).cpu().numpy()
        out = []
        for row, cnt in zip(order, n_legal):
            out.append([self._i2a(int(i), n, m) for i in row[:int(cnt)]])
        return out


# ---------------------------------------------------------------- arms
def pick(env, ranking, arm, tracker, counters):
    """First action in `ranking` allowed by the arm; counts vetoes."""
    dispatch_legal = None
    for act in ranking:
        kind = act[0]
        if arm in ("nondelay", "nondelay_dead") and kind == WAIT:
            if dispatch_legal is None:
                dispatch_legal = any(a[0] == DISPATCH for a in ranking)
            if dispatch_legal:
                counters["masked_wait"] += 1
                continue
        if arm in ("out_dead_only", "nondelay_dead") and kind == OUTSOURCE:
            if not env.is_dead(act[1]):
                counters["masked_outsource"] += 1
                continue
        if arm == "oracle_veto":
            ok, why = tracker.consistent(env, act)
            if not ok:
                counters["veto_" + why] += 1
                continue
        return act
    # every ranked action was filtered: fall back to the policy's first choice
    counters["fallback_exhausted"] += 1
    return ranking[0]


def alive_sets(env):
    return {k: {j for j in range(env.m) if env.alive(k, j)} for k in env.unscheduled}


def run_arm(arm, sols, ranker, batch_size=256, verbose=True):
    rows, out_rows = [], []
    groups = {}
    for i, s in enumerate(sols):
        groups.setdefault((len(s["inst"]["rho"]), s["m"]), []).append(i)
    t0 = time.time()
    for (n, m), idxs in groups.items():
        for c0 in range(0, len(idxs), batch_size):
            chunk = idxs[c0:c0 + batch_size]
            envs = [PMSCostEnv(**sols[i]["inst"]) for i in chunk]
            trackers = [PlanTracker(env, sols[i]["alloc"], sols[i]["starts"])
                        for env, i in zip(envs, chunk)]
            if ranker is not None:
                for i in chunk:
                    ranker.prepare(i, sols[i]["inst"])
            state = [dict(step=0, counters=dict(masked_wait=0, masked_outsource=0,
                                                 fallback_exhausted=0,
                                                 **{"veto_" + k: 0 for k in BREAK_KINDS}),
                          death_cause={}, out_records=[], n_wait=0,
                          n_disc_wait=0, first_break=None) for _ in chunk]
            while True:
                active = [b for b, env in enumerate(envs) if not env.is_done()]
                if not active:
                    break
                if ranker is None:
                    rankings = [greedy_cheap_ranking(envs[b]) for b in active]
                else:
                    rankings = ranker.rankings([chunk[b] for b in active],
                                               [envs[b] for b in active])
                for b, ranking in zip(active, rankings):
                    env, tr, st = envs[b], trackers[b], state[b]
                    act = pick(env, ranking, arm, tr, st["counters"])
                    kind = act[0]
                    before = alive_sets(env)
                    # plan consistency of the chosen action (first break)
                    if st["first_break"] is None:
                        ok, why = tr.consistent(env, act)
                        if not ok:
                            st["first_break"] = (st["step"], why, env.t)
                    if kind == OUTSOURCE:
                        k = act[1]
                        premature = bool(before.get(k))
                        cause = "premature" if premature else \
                            st["death_cause"].get(k, "forced_by_init")
                        st["out_records"].append(dict(job=k, step=st["step"], t=env.t,
                                                      cause=cause, e=env.out_cost[k],
                                                      planned_inhouse=int(k in tr.inhouse),
                                                      min_c=int(min(env.cost[k]))))
                    elif kind == WAIT:
                        st["n_wait"] += 1
                        if any(a[0] == DISPATCH for a in ranking):
                            st["n_disc_wait"] += 1
                    env.step(act)
                    st["step"] += 1
                    # deaths caused by this action
                    for k, was in before.items():
                        if k in env.unscheduled and was and not any(env.alive(k, j) for j in was):
                            st["death_cause"][k] = "forced_by_wait" if kind == WAIT \
                                else "forced_by_dispatch"
            for b, i in enumerate(chunk):
                env, s, st = envs[b], sols[i], state[b]
                env.verify_solution()
                causes = [o["cause"] for o in st["out_records"]]
                fb = st["first_break"]
                row = dict(arm=arm, instance_id=s["instance_id"], band=s["band"], m=m,
                           release_mode=s["release_mode"], opt=s["cost"], cost=env.total_cost,
                           gap_pct=100.0 * (env.total_cost - s["cost"]) / max(s["cost"], 1),
                           excess=env.total_cost - s["cost"], n_actions=st["step"],
                           n_wait=st["n_wait"], n_disc_wait=st["n_disc_wait"],
                           n_outsourced=env.n_outsourced,
                           expert_outsourced=sum(1 for a in s["alloc"] if a == 0),
                           out_pol_not_opt=sum(env.alloc[k] == 0 and s['alloc'][k] > 0 for k in range(env.n)),
                           out_opt_not_pol=sum(s['alloc'][k] == 0 and env.alloc[k] > 0 for k in range(env.n)),
                           out_premature=causes.count("premature"),
                           out_forced_by_wait=causes.count("forced_by_wait"),
                           out_forced_by_dispatch=causes.count("forced_by_dispatch"),
                           out_forced_by_init=causes.count("forced_by_init"),
                           out_planned_inhouse=sum(o["planned_inhouse"] for o in st["out_records"]),
                           first_break_step=fb[0] if fb else -1,
                           first_break_kind=fb[1] if fb else "none",
                           first_break_t=fb[2] if fb else -1,
                           first_break_frac=(fb[0] / max(st["step"], 1)) if fb else 1.0,
                           **st["counters"])
                rows.append(row)
                for o in st["out_records"]:
                    out_rows.append(dict(arm=arm, instance_id=s["instance_id"], band=s["band"],
                                         m=m, **o))
        if verbose:
            print(f"  [{arm}] bucket n={n} m={m}: {len(idxs)} instances "
                  f"({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(out_rows)


# ------------------------------------------------------------- summary
def summarize(df):
    agg = dict(n=("instance_id", "count"), gap=("gap_pct", "mean"),
               gap_med=("gap_pct", "median"), excess=("excess", "mean"),
               wait=("n_wait", "mean"), disc_wait=("n_disc_wait", "mean"),
               outs=("n_outsourced", "mean"), exp_outs=("expert_outsourced", "mean"),
               premature=("out_premature", "mean"), by_wait=("out_forced_by_wait", "mean"),
               by_dispatch=("out_forced_by_dispatch", "mean"),
               planned_inhouse_out=("out_planned_inhouse", "mean"),
               break_frac=("first_break_frac", "mean"))
    return df.groupby(["arm", "band"]).agg(**agg).round(2)


def break_table(df):
    t = pd.crosstab([df["arm"], df["band"]], df["first_break_kind"], normalize="index")
    return (100 * t).round(1)


def _md(df):
    try:
        return df.to_markdown()
    except ImportError:          # tabulate not installed
        return "```\n" + df.to_string() + "\n```"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--labels-dir")
    src.add_argument("--local-optima", action="store_true")
    ap.add_argument("--split-csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--checkpoint")
    ap.add_argument("--policy", choices=("greedy_cheap",), default=None)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--bands", default=None, help="comma list, e.g. loose")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    args.bands = args.bands.split(",") if args.bands else None
    assert (args.checkpoint is None) != (args.policy is None), \
        "give exactly one of --checkpoint / --policy"
    arms = [a for a in args.arms.split(",") if a]
    assert all(a in ARMS for a in arms), f"unknown arm in {arms}; choose from {ARMS}"
    os.makedirs(args.out, exist_ok=True)

    sols = load_solutions(args)
    print(f"{len(sols)} instances with proven optima; bands "
          f"{sorted(set(s['band'] for s in sols))}; m {sorted(set(s['m'] for s in sols))}")
    ranker = TorchRanker(args.checkpoint, args.device) if args.checkpoint else None
    label = os.path.basename(args.checkpoint) if args.checkpoint else args.policy

    frames, outs = [], []
    for arm in arms:
        print(f"arm {arm} ...")
        df, do = run_arm(arm, sols, ranker, batch_size=args.batch_size)
        df["policy"] = label
        frames.append(df)
        outs.append(do)
    per_inst = pd.concat(frames, ignore_index=True)
    per_out = pd.concat(outs, ignore_index=True) if any(len(o) for o in outs) else pd.DataFrame()
    per_inst.to_csv(os.path.join(args.out, "per_instance.csv"), index=False)
    per_out.to_csv(os.path.join(args.out, "per_outsource.csv"), index=False)

    summ = summarize(per_inst)
    brk = break_table(per_inst)
    veto_cols = [c for c in per_inst.columns if c.startswith("veto_") or c.startswith("masked_")
                 or c == "fallback_exhausted"]
    vet = per_inst.groupby(["arm", "band"])[veto_cols].mean().round(2)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Rollout diagnosis: {label}\n\n{len(sols)} instances, arms {arms}.\n\n")
        fh.write("Gap = mean of per-instance 100*(cost-opt)/opt. premature / by_wait / "
                 "by_dispatch = outsourced jobs per instance by cause; planned_inhouse_out = "
                 "outsourced jobs the optimum keeps in-house; break_frac = fraction of the "
                 "trajectory completed before the optimal plan becomes unreachable (1.0 = never).\n\n")
        fh.write("## Per arm x band\n\n" + _md(summ) + "\n\n")
        fh.write("## First break kind (% of instances)\n\n" + _md(brk) + "\n\n")
        fh.write("## Masks / vetoes per instance\n\n" + _md(vet) + "\n")
    pd.set_option("display.width", 220)
    print("\n" + summ.to_string())
    print("\nfirst break kind (% of instances):\n" + brk.to_string())
    print("\nmasks / vetoes per instance:\n" + vet.to_string())
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
