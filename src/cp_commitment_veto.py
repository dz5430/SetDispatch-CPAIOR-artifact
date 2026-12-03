# -*- coding: utf-8 -*-
"""
Policy + CP feasibility veto with an explicit in-house COMMITMENT
(COST_POLICY_DIAGNOSIS_AND_LABEL_REPAIR_DESIGN_20260920.md Sec. 4). Laptop
experiment on a trained checkpoint (e.g. B1.pth); no training, no Slurm.

The question a feasibility critic can answer is only meaningful relative to a
set I of jobs that must stay in-house. Here I comes from a root plan and the
critic is consulted ONLY when the policy's action leaves that plan:

  commitment      how I and the initial plan P are obtained            CP calls at root
  none            no commitment: the policy alone (baseline row)        0
  oracle          the optimum's in-house set and schedule (ceiling)     0
  policy          the policy's OWN witness: it is rolled out alone on   0
                  a fresh env; I = the jobs it kept in-house, P = the
                  schedule it produced (so without `+grow` the arm
                  reproduces `none` exactly, at zero CP cost)
  all_if_feasible check_sat on ALL jobs at t=0; FEASIBLE -> I = all,    1
                  P = the CP witness; otherwise fall through to `root`  (+1)
  all_or_policy   as all_if_feasible, but falls through to `policy`     1
  root            cost_to_go_detailed at t=0 (time limit --root-time);  1
                  I = its in-house set, P = its schedule; no incumbent
                  in time -> policy alone for that instance

Any name may carry the suffix `+grow` (`policy+grow`, `all_or_policy+grow`,
`oracle+grow`, `root+grow`): the outsource-grow veto below is then armed.

Rollout rule at every step, walking the policy's ranking of legal actions:
  * P-consistent action (dispatch of a committed job on its planned machine
    that leaves the machine's remaining planned sequence feasible; outsource
    of an uncommitted job; WAIT that breaks no planned sequence) -> take it,
    no CP call.
  * outsource of a committed job -> VETO without a CP call (P certifies it
    can be kept).
  * anything else (committed job on another machine or out of order, a wait
    that breaks a sequence, dispatch of an uncommitted job) -> ONE check_sat
    on the committed residual after the action; FEASIBLE -> take it and adopt
    the CP witness as the new P (an uncommitted job dispatched in-house joins
    I); INFEASIBLE or UNKNOWN -> veto. A per-instance budget (--max-calls,
    --cp-time) bounds the cost; past the budget every inconsistent action is
    vetoed, so the rollout follows P, which is feasible for I by construction.

Outsource-grow veto (`+grow` only): an outsource of an UNCOMMITTED job k is
P-consistent and normally free. With `+grow` it costs ONE check_sat on
I u {k} at the current state first; FEASIBLE -> the outsource is refused, k
joins I (`grown`), the CP witness becomes the new P and the walk continues
down the same ranking; INFEASIBLE / UNKNOWN / budget exhausted -> the
outsource is taken. A grown job is committed, so a later attempt to outsource
it hits the free `outsource_committed` veto.

Guarantee: every job in I (including the grown ones) finishes in-house. Not
guaranteed: cost <= P's cost (the policy may put a committed job on a dearer
machine than P did).

Decode: --decode base (argmax) or nondelay (WAIT masked whenever a dispatch is
legal; on this Type-A stock the optimum needs ~1.8 discretionary waits per
instance, so this is a legitimate deployment decode).

Timing is single-process and per instance (the pilot's 12-worker lesson);
CP model build time is included in cp_s.

Usage (laptop .venv: torch + ortools):
  python cp_commitment_veto.py --checkpoint outputs/.../B1.pth \\
      --labels-dir <pilot labels> --split-csv <split_assignment.csv> --split val \\
      --commitment none,oracle,policy+grow,all_or_policy+grow --decode nondelay \\
      --cp-time 1.0 --root-time 2.0 --max-calls 20 --out outputs/cp_veto_B1
  python cp_commitment_veto.py --policy greedy_cheap --local-optima --limit 24 \\
      --commitment none,policy,policy+grow --out /tmp/cp_check   # torch-free code check
Outputs: per_instance.csv, summary.md.
"""
import argparse
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pms_cost_env import DISPATCH, OUTSOURCE, WAIT, PMSCostEnv  # noqa: E402
import diagnose_rollouts as diag  # noqa: E402
from CP_critic import ResidualState, _build_intervals, cost_to_go_detailed  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

COMMITMENTS = ("none", "oracle", "policy", "all_if_feasible", "all_or_policy", "root")
GROW_SUFFIX = "+grow"


def parse_commitment(name):
    """`policy+grow` -> ('policy', True). The full name stays the arm label."""
    grow = name.endswith(GROW_SUFFIX)
    base = name[:-len(GROW_SUFFIX)] if grow else name
    assert base in COMMITMENTS, f"choose from {COMMITMENTS} (optionally +grow)"
    return base, grow


# ------------------------------------------------------------------ CP side
def residual_state(env, jobs, q=None):
    """ResidualState of `jobs` (original indices, all unscheduled) from q."""
    return ResidualState.from_instance(env.rho, env.eps, env.tau, env.cost, env.out_cost,
                                       q=list(env.q if q is None else q), remaining=sorted(jobs))


def check_sat_plan(state, time_limit, workers=1, hint=None, first_solution=False):
    """check_sat that also returns a witness: (verdict, alloc_map, starts_map,
    seconds incl. model build). alloc_map: job -> machine 1..m.

    The model carries the in-house cost as objective so the witness is a
    sensible fallback plan, not an arbitrary feasible one; INFEASIBLE remains
    a proof either way. `hint` (job -> machine 1..m, the previous plan) steers
    the search so an accepted deviation changes the plan as little as
    possible; `first_solution=True` stops at the first feasible schedule
    (veto checks: speed), False searches until the time limit (root plan)."""
    t0 = time.perf_counter()
    if not state.jobs:
        return "FEASIBLE", {}, {}, 0.0
    model = cp_model.CpModel()
    x, starts, _, _ = _build_intervals(model, state, allow_outsource=False)
    model.minimize(sum(jb["cost"][j] * x[p, j] for p, jb in enumerate(state.jobs)
                       for j in range(state.m) if (p, j) in x))
    if hint:
        for p, jb in enumerate(state.jobs):
            want = hint.get(jb["idx"])
            for j in range(state.m):
                if (p, j) in x and want is not None:
                    model.add_hint(x[p, j], int(want == j + 1))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.stop_after_first_solution = bool(first_solution)
    status = solver.solve(model)
    el = time.perf_counter() - t0
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        alloc, st = {}, {}
        for p, jb in enumerate(state.jobs):
            for j in range(state.m):
                if (p, j) in x and solver.value(x[p, j]):
                    alloc[jb["idx"]] = j + 1
                    st[jb["idx"]] = int(solver.value(starts[p, j]))
                    break
        assert len(alloc) == len(state.jobs), "witness misses a job"
        return "FEASIBLE", alloc, st, el
    if status == cp_model.INFEASIBLE:
        return "INFEASIBLE", None, None, el
    return "UNKNOWN", None, None, el


def policy_witness(inst, ranking_fn, decode, counters):
    """The policy's own schedule as the commitment: it is rolled out ALONE on
    a fresh env (no commitment, no CP), so S0 is complete and feasible.
    -> (I0, alloc_map, starts_map, cost of S0). No CP is solved; the wall
    clock is charged to root_s like any other root plan."""
    t0 = time.perf_counter()
    w = PMSCostEnv(**inst)
    rollout_with_veto(w, ranking_fn, None, decode, 0.0, 0, counters)
    counters["root_calls"] += 1
    counters["root_s"] += time.perf_counter() - t0
    inhouse = {k for k, a in enumerate(w.alloc) if a > 0}
    return (inhouse, {k: w.alloc[k] for k in inhouse},
            {k: w.starts[k] for k in inhouse}, w.total_cost)


def root_plan(env, commitment, root_time, counters, inst=None, ranking_fn=None,
              decode="base"):
    """-> (inhouse set I, alloc_map, starts_map, tier used, witness cost) or
    (None, ...) for 'policy alone'. Machines are 1-based in alloc_map;
    the witness cost is None for every source but `policy`."""
    if commitment == "none":
        return None, None, None, "none", None
    if commitment == "oracle":
        raise ValueError("oracle plans come from the optimum, not from here")
    all_jobs = sorted(env.unscheduled)
    if commitment in ("all_if_feasible", "all_or_policy"):
        verdict, alloc, st, el = check_sat_plan(residual_state(env, all_jobs), root_time,
                                                first_solution=False)
        counters["root_calls"] += 1
        counters["root_s"] += el
        if verdict == "FEASIBLE":
            return set(all_jobs), alloc, st, "all", None
        counters["root_all_" + verdict.lower()] += 1
    if commitment in ("policy", "all_or_policy"):
        # the policy's own witness (the fall-through of all_or_policy)
        inhouse, alloc, st, cost = policy_witness(inst, ranking_fn, decode, counters)
        return inhouse, alloc, st, "policy", cost
    # root cost-to-go incumbent (also the fall-through of all_if_feasible)
    res = cost_to_go_detailed(residual_state(env, all_jobs), time_limit=root_time, workers=1)
    counters["root_calls"] += 1
    counters["root_s"] += res["wall_s"]
    if res["plan"] is None:
        counters["root_no_incumbent"] += 1
        return None, None, None, "none", None
    alloc, st, inhouse = {}, {}, set()
    for k, item in zip(all_jobs, res["plan"]):
        if item[0] == "M":
            _, j, start, _ = item
            alloc[k] = j + 1
            st[k] = int(start)
            inhouse.add(k)
    return inhouse, alloc, st, ("root_proven" if res["proven"] else "root"), None


# ------------------------------------------------------------- commitment
class Commitment:
    """The committed in-house set I and a feasible plan P for it (assignment +
    per-machine order), tracked against the live env. Only jobs still
    unscheduled are planned; jobs outside I are the policy's to price."""

    def __init__(self, env, inhouse, alloc_map, starts_map):
        self.m = env.m
        self.initial = set(inhouse)          # the root commitment (the guarantee is about it)
        self.grown = set()                   # jobs the +grow veto added to I later
        self.replace_plan(inhouse, alloc_map, starts_map)

    def replace_plan(self, inhouse, alloc_map, starts_map):
        """Adopt a new feasible plan for the committed jobs still unscheduled."""
        self.inhouse = set(inhouse)
        self.alloc = {k: alloc_map[k] for k in self.inhouse}   # job -> machine 1..m
        self.order_on = [sorted((k for k, a in self.alloc.items() if a == j + 1),
                                key=lambda k: (starts_map[k], k)) for j in range(self.m)]

    def served(self, k):
        """A committed job was dispatched: it leaves the plan of the residual."""
        self.inhouse.discard(k)
        self.alloc.pop(k, None)
        self.order_on = [[j for j in seq if j != k] for seq in self.order_on]

    @classmethod
    def from_optimum(cls, env, alloc, starts):
        inhouse = {k for k, a in enumerate(alloc) if a > 0}
        return cls(env, inhouse, {k: alloc[k] for k in inhouse}, {k: starts[k] for k in inhouse})

    # -- the plan is read only through these two -----------------------------

    def remaining(self, env):
        return [k for k in self.inhouse if k in env.unscheduled]

    def machine_feasible(self, env, j, q_j, skip=None):
        seq = [k for k in self.order_on[j] if k in env.unscheduled and k != skip]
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

    def feasible_from(self, env):
        return all(self.machine_feasible(env, j, env.q[j]) for j in range(env.m))

    def consistent(self, env, action):
        """(True, None) if P survives `action` unchanged; else (False, kind)."""
        kind = action[0]
        if kind == WAIT:
            js = env.jstar
            return (True, None) if self.machine_feasible(env, js, env.q[js] + 1) \
                else (False, "wait_kill")
        if kind == OUTSOURCE:
            return (False, "outsource_committed") if action[1] in self.inhouse else (True, None)
        _, k, j = action
        if k not in self.inhouse:
            return False, "dispatch_uncommitted"
        if self.alloc[k] != j + 1:
            return False, "dispatch_offplan"
        finish = max(env.q[j], env.rho[k]) + env.tau[k][j]
        return (True, None) if self.machine_feasible(env, j, finish, skip=k) \
            else (False, "dispatch_kill")


def grow_on_outsource_check(env, commitment, k, cp_time, max_calls, counters, check_observer=None, grow_skip_fn=None):
    """`+grow`: the policy wants to outsource the UNCOMMITTED job k. ONE
    check_sat on I u {k} at the CURRENT state (no step: the question is
    whether k can be kept, not what happens after it is dropped).
    -> True when k was grown into I and the outsource must be refused."""
    if counters["cp_calls"] >= max_calls:
        counters["grow_budget_skipped"] += 1
        return False
    if grow_skip_fn is not None and grow_skip_fn(env,k,commitment):
        counters['grow_head_skipped'] = counters.get('grow_head_skipped',0)+1
        return False
    committed = set(commitment.remaining(env))
    verdict, alloc, st, el = check_sat_plan(residual_state(env, committed | {k}), cp_time,
                                            hint=commitment.alloc, first_solution=True)
    counters["cp_calls"] += 1
    counters["cp_s"] += el
    counters["cp_" + verdict.lower()] += 1
    if check_observer is not None:
        check_observer(env,k,verdict)
    if verdict == "FEASIBLE":
        commitment.replace_plan(committed | {k}, alloc, st)
        commitment.grown.add(k)
        counters["grow_outsource"] += 1
        return True
    counters["grow_refused_" + verdict.lower()] += 1
    return False


def rollout_with_veto(env, ranking_fn, commitment, decode, cp_time, max_calls, counters,
                      grow_on_outsource=False, state_observer=None, check_observer=None, grow_skip_fn=None):
    """One instance. Returns the env at termination; counters are updated."""
    steps = 0
    while not env.is_done():
        steps += 1
        assert steps < 10000, "rollout did not terminate"
        ranking = ranking_fn(env)
        full_ranking = ranking
        if decode == "nondelay" and any(a[0] == DISPATCH for a in ranking):
            ranking = [a for a in ranking if a[0] != WAIT]
        chosen = None
        if commitment is None:
            chosen = ranking[0]
        else:
            for act in ranking:
                ok, why = commitment.consistent(env, act)
                if ok and grow_on_outsource and act[0] == OUTSOURCE \
                        and act[1] not in commitment.inhouse:
                    if grow_on_outsource_check(env, commitment, act[1], cp_time,
                                               max_calls, counters, check_observer=check_observer, grow_skip_fn=grow_skip_fn):
                        continue      # k is committed now; judge the rest against the new P
                if ok:
                    chosen = act
                    break
                if why == "outsource_committed":
                    counters["veto_outsource_committed"] += 1
                    continue
                if counters["cp_calls"] >= max_calls:
                    counters["veto_budget"] += 1
                    continue
                # ONE CP call: can the committed residual still finish after `act`?
                snap = env.snapshot()
                env.step(act)
                committed = set(commitment.remaining(env))   # committed AND still unscheduled
                state = residual_state(env, committed)        # from the q AFTER the action
                env.restore(snap)
                verdict, alloc, st, el = check_sat_plan(state, cp_time, hint=commitment.alloc,
                                                        first_solution=True)
                counters["cp_calls"] += 1
                counters["cp_s"] += el
                counters["cp_" + verdict.lower()] += 1
                if verdict == "FEASIBLE":
                    chosen = act
                    # P = the witness for the committed residual; the acting job (if a
                    # dispatch) is served by `act` itself and needs no plan
                    if act[0] == DISPATCH and act[1] not in commitment.inhouse:
                        counters["grow"] += 1          # an uncommitted job kept in-house
                    commitment.replace_plan(committed, alloc, st)
                    counters["cp_accepted"] += 1
                    break
                counters["veto_cp_" + verdict.lower()] += 1
            if chosen is None:
                counters["fallback"] += 1
                # Non-delay is a preference, not permission to violate I.
                # The retained witness may require WAIT after all dispatches
                # were vetoed or the CP budget was exhausted.
                chosen = next((act for act in full_ranking
                               if commitment.consistent(env, act)[0]), None)
                assert chosen is not None, "feasible commitment has no certified fallback"
        if state_observer is not None:
            state_observer(env,chosen)
        env.step(chosen)
        if commitment is not None and chosen[0] == DISPATCH and chosen[1] in commitment.inhouse:
            commitment.served(chosen[1])
    return env


# ------------------------------------------------------------------- data
def load_solutions(args):
    ns = argparse.Namespace(local_optima=args.local_optima, labels_dir=args.labels_dir,
                            split_csv=args.split_csv, split=args.split, bands=None,
                            limit=args.limit, seed=args.seed)
    return diag.load_solutions(ns)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--labels-dir")
    src.add_argument("--local-optima", action="store_true")
    ap.add_argument("--split-csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--checkpoint")
    ap.add_argument("--policy", choices=("greedy_cheap",), default=None)
    ap.add_argument("--commitment", default="none,oracle,all_if_feasible,root",
                    help=f"comma list of {COMMITMENTS}, each optionally with a '+grow' suffix")
    ap.add_argument("--decode", default="nondelay", choices=("base", "nondelay"))
    ap.add_argument("--cp-time", type=float, default=1.0, help="seconds per veto check")
    ap.add_argument("--root-time", type=float, default=2.0, help="seconds for the root plan")
    ap.add_argument("--max-calls", type=int, default=20, help="veto checks per instance")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    assert (args.checkpoint is None) != (args.policy is None), "give --checkpoint or --policy"
    commitments = [c for c in args.commitment.split(",") if c]
    parsed = [parse_commitment(c) for c in commitments]
    os.makedirs(args.out, exist_ok=True)

    sols = load_solutions(args)
    print(f"{len(sols)} instances; commitments {commitments}; decode {args.decode}; "
          f"cp_time {args.cp_time}s, root_time {args.root_time}s, max_calls {args.max_calls}")
    ranker = diag.TorchRanker(args.checkpoint, args.device) if args.checkpoint else None
    label = os.path.basename(args.checkpoint) if args.checkpoint else args.policy

    rows = []
    for ci, (commitment_name, (base, grow)) in enumerate(zip(commitments, parsed)):
        t_arm = time.time()
        for i, s in enumerate(sols):
            env = PMSCostEnv(**s["inst"])
            if ranker is not None:
                ranker.prepare(i, s["inst"])
                ranking_fn = lambda e, i=i: ranker.rankings([i], [e])[0]
            else:
                ranking_fn = diag.greedy_cheap_ranking
            counters = dict(cp_calls=0, cp_s=0.0, cp_feasible=0, cp_infeasible=0, cp_unknown=0,
                            cp_accepted=0, grow=0, veto_outsource_committed=0, veto_cp_infeasible=0,
                            veto_cp_unknown=0, veto_budget=0, fallback=0, root_calls=0, root_s=0.0,
                            root_all_infeasible=0, root_all_unknown=0, root_no_incumbent=0,
                            grow_outsource=0, grow_refused_infeasible=0, grow_refused_unknown=0,
                            grow_budget_skipped=0)
            t0 = time.perf_counter()
            witness_cost = None
            if base == "oracle":
                commitment = Commitment.from_optimum(env, s["alloc"], s["starts"])
                tier = "oracle"
                n_committed = len(commitment.inhouse)
            else:
                inhouse, alloc, st, tier, witness_cost = root_plan(
                    env, base, args.root_time, counters, inst=s["inst"],
                    ranking_fn=ranking_fn, decode=args.decode)
                commitment = Commitment(env, inhouse, alloc, st) if inhouse is not None else None
                n_committed = len(inhouse) if inhouse is not None else 0
            rollout_with_veto(env, ranking_fn, commitment, args.decode, args.cp_time,
                              args.max_calls, counters, grow_on_outsource=grow)
            wall = time.perf_counter() - t0
            env.verify_solution()
            kept = commitment is None or \
                all(env.alloc[k] > 0 for k in commitment.initial | commitment.grown)
            assert kept, f"{s['instance_id']}: a committed job was outsourced"
            rows.append(dict(commitment=commitment_name, tier=tier, instance_id=s["instance_id"],
                             band=s["band"], m=s["m"], release_mode=s["release_mode"],
                             opt=s["cost"], cost=env.total_cost, witness_cost=witness_cost,
                             gap_pct=100.0 * (env.total_cost - s["cost"]) / max(s["cost"], 1),
                             n_wait=sum(1 for a, _ in env.history if a[0] == WAIT),
                             n_outsourced=env.n_outsourced,
                             expert_outsourced=sum(1 for a in s["alloc"] if a == 0),
                             out_pol_not_opt=sum(1 for k in range(env.n)
                                                 if env.alloc[k] == 0 and s["alloc"][k] > 0),
                             out_opt_not_pol=sum(1 for k in range(env.n)
                                                 if s["alloc"][k] == 0 and env.alloc[k] > 0),
                             n_committed=n_committed,
                             n_grown=len(commitment.grown) if commitment is not None else 0,
                             wall_s=wall, kept_all=kept, **counters))
        print(f"  [{commitment_name}] {len(sols)} instances in {time.time() - t_arm:.0f}s")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "per_instance.csv"), index=False)

    agg = dict(n=("instance_id", "count"), gap=("gap_pct", "mean"), gap_med=("gap_pct", "median"),
               p90=("gap_pct", lambda s: s.quantile(0.9)), gap_max=("gap_pct", "max"),
               outs=("n_outsourced", "mean"), exp_outs=("expert_outsourced", "mean"),
               waits=("n_wait", "mean"), committed=("n_committed", "mean"),
               cp_calls=("cp_calls", "mean"), cp_s=("cp_s", "mean"), root_s=("root_s", "mean"),
               wall_s=("wall_s", "mean"), accepted=("cp_accepted", "mean"), grow=("grow", "mean"),
               veto_out=("veto_outsource_committed", "mean"), veto_inf=("veto_cp_infeasible", "mean"),
               veto_unk=("veto_cp_unknown", "mean"), veto_budget=("veto_budget", "mean"),
               grow_out=("grow_outsource", "mean"), grow_ref_inf=("grow_refused_infeasible", "mean"),
               grow_ref_unk=("grow_refused_unknown", "mean"),
               grow_skip=("grow_budget_skipped", "mean"))
    summ = df.groupby(["commitment", "band"]).agg(**agg).round(3)
    overall = df.groupby("commitment").agg(**agg).round(3)
    tiers = pd.crosstab(df.commitment, df.tier)
    lines = [f"# Policy + CP commitment veto: {label} ({args.decode} decode)", "",
             f"{len(sols)} instances; cp_time {args.cp_time}s per check, root_time {args.root_time}s, "
             f"max {args.max_calls} checks per instance; single-process wall clock per instance "
             "(CP model build included in cp_s / root_s).", "",
             "## Overall", "", diag._md(overall), "",
             "## By band", "", diag._md(summ), "",
             "## Root tier used (per commitment)", "", diag._md(tiers), "",
             "Reading: `none` is the policy alone; `oracle` the ceiling (optimum's in-house set; not "
             "deployable); `policy` commits the policy's own witness schedule, so without `+grow` it "
             "must equal `none` row by row (`witness_cost` = that witness's cost); `all_if_feasible` "
             "commits every job when one root check_sat proves it can be done (exactly right on "
             "loose), `all_or_policy` falls through to the policy witness instead of to `root`; "
             "`root` commits the in-house set of a root cost-to-go incumbent. A `+grow` arm spends "
             "one CP check per attempted outsource of an uncommitted job and keeps the job when it "
             "can be kept: `grow_out` = outsources refused that way (jobs added to I), "
             "`grow_ref_inf` / `grow_ref_unk` = refusals the CP could not support, `grow_skip` = "
             "attempts past the call budget. `cp_calls` are veto plus grow checks beyond the root "
             "call; `veto_out` needs no CP. `grow` = uncommitted jobs the policy kept in-house with "
             "CP's approval. `out_pol_not_opt` / `out_opt_not_pol` = jobs outsourced here but not by "
             "the optimum, and the reverse.", ""]
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines))
    pd.set_option("display.width", 240)
    print("\n" + overall.to_string())
    print("\n" + summ.to_string())
    print("\n" + tiers.to_string())
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
