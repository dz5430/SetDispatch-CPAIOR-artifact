# -*- coding: utf-8 -*-
"""
Sequential dispatching environment for cost-objective PMS with hard deadlines
and outsourcing:  R | r_i, dbar_i, rej | sum c_ij y_ij + sum e_i u_i.

This is the decoder every Stage-2 policy and every imitation label shares
(COST_SETDISPATCH_DESIGN.md v2, Sec.1-3 and Appendix A). It exists because
`CPAIOR_formulation_and_MDP.md` Sec.1 Remark 1 (non-delay sufficiency) is FALSE:
waiting for an unreleased job while a machine sits free can strictly beat any
non-delay schedule. Counterexample (test_pms_cost_env.py::test_waiting_*):
M1/M2 unrelated, A: r=0 d=10 p=(4,20), B: r=1 d=2 p=(1,20), c=2 on M1 and 7 on
M2, e=10. Dispatching A at t=0 forces B out and costs 12; idling M1 until t=1,
running B on [1,2) and A on [2,6), costs 4. So waiting is a first-class action
here, not an idle transition that fires only when nothing is eligible.

STATE  (formulation doc Sec.3 notation)
    q      machine-availability vector (q_j = time machine j next falls free)
    U      unscheduled/unserved jobs
    t      decision time,  t = min_j q_j
    j*     earliest-available machine, argmin_j q_j (lowest index on ties)
    E      eligible set, { k in U : r_k <= t }

PREDICATES  (one definition, used by env, features and labels alike)
    alive(k, j)  := k in U and max(q_j, r_k) + p_kj <= dbar_k   (release NOT required)
    legal(k, j)  := alive(k, j) and r_k <= t                     (== can_dispatch == pair_mask)
    dead(k)      := k in U and no j with alive(k, j)
    T_alive      := max{ dbar_k - p_kj : alive(k, j) }            (None if no alive pair)
    nxt          := next_event_time()
                  = min({r_k : k in U, r_k > t} U {q_j : q_j > t}), None if empty
    T_wait       := max of the defined values among {T_alive, nxt}; None if both undefined

ACTIONS
    ("dispatch", k, j)  legal iff legal(k, j). Start = max(q_j, r_k);
                        q_j <- start + p_kj; U -= {k}. Cost c_kj.
                        The OWN-DEADLINE MASK max(q_j, r_k) + p_kj <= dbar_k is
                        local and exact. j is NOT restricted to j*: the
                        pair-action policy of the IJOC line scores (job,
                        machine) over every machine, and restricting dispatch
                        to j* would make some optimal schedules unreachable (an
                        optimum may leave the earliest-free machine idle for
                        good).
    ("outsource", k)    legal iff k in U -- deliberately U and not E.
                        Outsourcing costs e_k, consumes no capacity and is
                        time-independent, so gating it on release would force
                        a policy to wait out the horizon merely to price a
                        late-released job. This widens the doc's Sec.3 draft
                        (which writes the outsourcing option as the j = 0
                        column over E).
    ("wait",)           UNIT STEP ON j*: q_{j*} <- t + 1. Legal iff T_wait is
                        defined and t + 1 <= T_wait. Cost 0.

WHY WAIT IS A UNIT STEP (Sec.0 measurements). The previous decoder advanced
q_{j*} straight to the next event (a release or another machine's completion).
That reaches only event-aligned idle, and the labels are not event-aligned:
of the 1,199 proven n=60 optima in outputs/typeA_60_training_gate (Gurobi,
time-indexed formulation) only ~9 % have raw start times that a chain of event
waits could reproduce (54/600 perturbed-release, 50/599 zero-release), and
~35 % of in-house jobs start strictly after their semi-active left shift. Cost
is start-time independent, so the solver has no reason to left-shift; the idle
is solver-arbitrary, but it is what the expert did, and requirement (a) of the
label contract is that the expert's own start times are reproduced. An
integer-target wait ("wait to T") was evaluated and rejected: its
plan-consistent target set is the whole interval (t, next expert start], so
any set-valued loss degenerates to unit stepping anyway. The unit step is the
minimal extension of the event wait (an event wait is a chain of unit waits)
that reaches EVERY integer start time, and it keeps the single wait logit of
the source WaitAwarePairDispatchPolicy.

The ceiling T_wait includes nxt so that waiting toward the next event is
always legal when an event exists (this is what lets GreedyCheapFeasible mirror
CP_critic_benchmark.myopic_trajectory, which jumps its clock to the next event
regardless of alive starts) and includes T_alive so that a machine can idle
toward an alive pair's latest start even when no event remains. Termination:
every WAIT raises q_{j*} by one, every q_j stays bounded by max(dbar_max,
r_max) (a wait never exceeds T_wait, a dispatch never exceeds a deadline), and
dispatch/outsource each remove a job from U. WAIT acts on j* only; asynchronous
idle is still reachable: to hold machine A to 17 while B dispatches at 12, A is
stepped while it is j*; once q_A > q_B, B becomes j* and dispatches. Ties
resolve to the lowest index, so a machine that must overtake a tied lower-index
machine steps once more.

`is_legal(action)` is the single source of truth: `step()`, `legal_actions()`
and `legal_masks()` are all built from it, so the list, the predicate and the
masks cannot drift. Malformed tuples (wrong arity, j >= m, non-int indices,
unknown kinds, non-tuples) are simply illegal, never exceptions.

INTEGRALITY. Every instance datum, assignment and start time is converted with
`as_int`, which asserts that the value IS an integer (to 1e-9) instead of
truncating it. A silent int() would let a non-integral expert start
"replay exactly" at a different time, because the exact-replay assertion
compares env.starts with the truncated value and cannot see the truncation.

Cost is additive over actions and the return is exactly objective (F1).
Termination: U empty. The process never dead-ends -- outsourcing is always
available -- and always terminates (see above).

EXACT-REPLAY CONTRACT (the hard requirement for imitation labels)
`replay_solution` drives an arbitrary MIP/CP solution -- its assignment,
outsourced set and per-machine sequences -- through the SAME `is_legal` /
`step` used at inference, and asserts afterwards that the env's alloc equals
the expert's and that the cost matches. The clock is never advanced by fiat:
expert idle is reached only through ("wait",) actions the policy itself could
take, so every recorded (state, action) is one the policy can reach and
imitate. What the replay does with the expert's START TIMES is the
`canonical` (all three are admissible labels since the 20 Sept 2026 revision,
LABEL_CANONICALS; the pilot of 17-20 Sept was trained on `raw`):

  raw          reproduce the solver's raw start times exactly (asserted).
               This is what the first pilot trained on, and it is why that
               pilot over-waited: cost is start-time independent, so inside a
               wide deadline window the time-indexed MIP places a start
               anywhere, and the unit-WAIT decoder turns that idle into WAIT
               labels -- 97.8 per loose n=60 optimum (62 % of loose states),
               against 4.9 once the same schedules are left-shifted, and 0 on
               every zero-release optimum. Kept as the reference arm.
  semi_active  `semi_active_starts()`: keeping each machine's assignment and
               job order, each job starts at max(r_k, completion of its
               predecessor). Left-shifting in sequence order only moves starts
               earlier, so deadlines still hold, and cost is start-time
               independent, so the objective is untouched: the left-shifted
               schedule is another member of the optimal set. Starts are
               asserted equal to the left shift.
  plan_safe    the order within a machine is also solver-arbitrary (at a
               typical loose state ~20 (job, planned machine) dispatches keep
               the plan feasible while the due-head rule names ~2), so the
               driver dispatches ANY plan-safe pair -- a job on its planned
               machine whose remaining planned sequence, left-shifted after
               it, still meets every deadline -- and labels the WHOLE
               plan-safe set as positives; it waits only when no plan-safe
               dispatch exists. Start times are free (not asserted); the
               contract is assignment + outsourced set + cost. Any plan-safe
               choice at every step reproduces the optimum (verified on all
               1,199 local n=60 optima with head, slack-key and uniformly
               random choice: outputs/wait_label_diagnosis_20260920/).

Under plan_safe the WAIT share of label states falls from 42.2 % (raw) to
2.9 %, the state count by 41 %, and the remaining waits are structural (the
head of j* is unreleased). The semi-active driver also remains the online
CP-incumbent path of Stage2_policies.py, where the plan is the policy's own.

Outsourcing is time-independent, so an expert solution does not say WHEN an
outsourced job is priced; the driver needs a rule that is a function of the
state and the plan (Sec.3). Three are implemented and all replay exactly:
`late` (due iff dead), `early` (due iff released or dead) and `latest`
(default: due iff dead, or legally dispatchable now and not after the driver's
next in-house action). `latest` exists because on this stock every expert
outsource under `late` sits at a dead state (11,862/11,862), where no dispatch
of that job is in the softmax and the outsource head could learn only
"dead -> outsource", while `early` places 87 % of them at the root state.
"""

import numpy as np

DISPATCH = "dispatch"
OUTSOURCE = "outsource"
WAIT = "wait"
WAIT_ACTION = (WAIT,)

CANONICALS = ("raw", "semi_active", "plan_safe")
# canonicals that may be written into a TRAINING split (make_cost_labels,
# TrajectoryDataset). All three since 20 Sept 2026; a future diagnostic-only
# canonical would be listed in CANONICALS but not here.
LABEL_CANONICALS = ("raw", "semi_active", "plan_safe")
OUTSOURCE_TIMINGS = ("latest", "early", "late")

DECODER_VERSION = ("pms_cost_env/v2-unit-wait/jstar-lowest-index/"
                   "due-key-slack-cost-k-j/outsource-(d,k)")


def _is_index(v):
    """A genuine integer index: int or numpy integer, never bool or float."""
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def as_int(v):
    """Checked integer conversion: raises instead of truncating (see module
    doc, INTEGRALITY). Accepts ints, numpy numbers and integral floats."""
    iv = int(round(float(v)))
    assert abs(float(v) - iv) < 1e-9, f"non-integral value {v!r}"
    return iv


class PMSCostEnv:
    """rho/eps/out_cost: per-job lists. tau/cost: per-job lists over machines."""

    def __init__(self, rho, eps, tau, cost, out_cost):
        self.rho = [as_int(v) for v in rho]
        self.eps = [as_int(v) for v in eps]
        self.tau = [[as_int(v) for v in row] for row in tau]
        self.cost = [[as_int(v) for v in row] for row in cost]
        self.out_cost = [as_int(v) for v in out_cost]
        self.n = len(self.rho)
        assert self.n >= 1, "empty instance"
        self.m = len(self.tau[0])
        assert self.m >= 1, "instance without machines"
        assert all(len(r) == self.m for r in self.tau), "ragged tau"
        assert all(len(r) == self.m for r in self.cost), "ragged cost"
        assert len(self.tau) == len(self.cost) == self.n, "tau/cost rows != n"
        assert len(self.eps) == len(self.out_cost) == self.n, \
            f"length mismatch: rho {self.n}, eps {len(self.eps)}, " \
            f"out_cost {len(self.out_cost)}"
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        self.q = [0] * self.m
        self.unscheduled = set(range(self.n))
        self.alloc = [None] * self.n     # 1..m in-house, 0 outsourced
        self.starts = [-1] * self.n
        self.total_cost = 0
        self.inhouse_cost = 0
        self.outsource_cost = 0
        self.n_outsourced = 0
        self.history = []
        return self.state

    @property
    def t(self):
        return min(self.q)

    @property
    def jstar(self):
        return min(range(self.m), key=lambda j: self.q[j])

    @property
    def eligible(self):
        t = self.t
        return sorted(k for k in self.unscheduled if self.rho[k] <= t)

    @property
    def state(self):
        return dict(q=tuple(self.q), U=frozenset(self.unscheduled), t=self.t,
                    jstar=self.jstar, E=tuple(self.eligible))

    def is_done(self):
        return not self.unscheduled

    def snapshot(self):
        """Everything step() mutates, copied. For lookahead and tests."""
        return (list(self.q), set(self.unscheduled), list(self.alloc),
                list(self.starts), self.total_cost, self.inhouse_cost,
                self.outsource_cost, self.n_outsourced, list(self.history))

    def restore(self, snap):
        (q, unsched, alloc, starts, total, inhouse, outsource, n_out,
         history) = snap
        self.q = list(q)
        self.unscheduled = set(unsched)
        self.alloc = list(alloc)
        self.starts = list(starts)
        self.total_cost = total
        self.inhouse_cost = inhouse
        self.outsource_cost = outsource
        self.n_outsourced = n_out
        self.history = list(history)

    # ----------------------------------------------------------- predicates
    def alive(self, k, j):
        """k still unserved and machine j could still meet its deadline if it
        started k as early as possible. Release is NOT required: an unreleased
        job is alive as long as some machine can still take it later."""
        return k in self.unscheduled and \
            max(self.q[j], self.rho[k]) + self.tau[k][j] <= self.eps[k]

    def can_dispatch(self, k, j):
        """legal(k, j): alive and released. The own-deadline mask, local and
        exact; equals the pair mask of legal_masks()."""
        return self.alive(k, j) and self.rho[k] <= self.t

    def is_dead(self, k):
        """Unserved and no machine can serve it any more: outsourcing is forced."""
        return k in self.unscheduled and \
            not any(self.alive(k, j) for j in range(self.m))

    def next_event_time(self):
        """Earliest release of a remaining job or other machine availability
        strictly after t. None when no event remains."""
        t = self.t
        cands = [self.rho[k] for k in self.unscheduled if self.rho[k] > t]
        cands += [qj for qj in self.q if qj > t]
        return min(cands) if cands else None

    def T_alive(self):
        """Latest start of any alive pair; None when every job is dead."""
        best = None
        for k in self.unscheduled:
            for j in range(self.m):
                if self.alive(k, j):
                    v = self.eps[k] - self.tau[k][j]
                    if best is None or v > best:
                        best = v
        return best

    def wait_ceiling(self):
        """T_wait: the largest defined value among T_alive and the next event."""
        vals = [v for v in (self.T_alive(), self.next_event_time())
                if v is not None]
        return max(vals) if vals else None

    # -------------------------------------------------------------- legality
    def is_legal(self, action):
        """Single source of truth. Malformed input is illegal, not an error."""
        if self.is_done():
            return False
        if not isinstance(action, tuple) or not action:
            return False
        kind = action[0]
        if kind == DISPATCH:
            if len(action) != 3:
                return False
            _, k, j = action
            if not (_is_index(k) and _is_index(j)):
                return False
            if not (0 <= k < self.n and 0 <= j < self.m):
                return False
            return self.can_dispatch(int(k), int(j))
        if kind == OUTSOURCE:
            if len(action) != 2:
                return False
            k = action[1]
            if not _is_index(k) or not (0 <= k < self.n):
                return False
            return int(k) in self.unscheduled
        if kind == WAIT:
            if len(action) != 1:
                return False
            ceiling = self.wait_ceiling()
            return ceiling is not None and self.t + 1 <= ceiling
        return False

    def legal_actions(self):
        """Dispatches (k asc, j asc), outsources (k asc), then WAIT if legal."""
        if self.is_done():
            return []
        acts = [(DISPATCH, k, j) for k in sorted(self.unscheduled)
                for j in range(self.m) if self.is_legal((DISPATCH, k, j))]
        acts += [(OUTSOURCE, k) for k in sorted(self.unscheduled)
                 if self.is_legal((OUTSOURCE, k))]
        if self.is_legal(WAIT_ACTION):
            acts.append(WAIT_ACTION)
        return acts

    def legal_masks(self):
        """(pair_mask[n, m], out_mask[n], wait_mask) -- the flat action layout
        of the policy. Built from is_legal, like everything else."""
        pair = np.zeros((self.n, self.m), dtype=bool)
        out = np.zeros(self.n, dtype=bool)
        for k in self.unscheduled:
            out[k] = self.is_legal((OUTSOURCE, k))
            for j in range(self.m):
                pair[k, j] = self.is_legal((DISPATCH, k, j))
        return pair, out, bool(self.is_legal(WAIT_ACTION))

    # ----------------------------------------------------------- transition
    def step(self, action):
        """Applies `action`, returns (incremental_cost, done)."""
        assert not self.is_done(), "step() on a terminated episode"
        assert self.is_legal(action), f"illegal action {action!r}"
        kind = action[0]

        if kind == DISPATCH:
            _, k, j = action
            k, j = int(k), int(j)
            start = max(self.q[j], self.rho[k])
            self.q[j] = start + self.tau[k][j]
            self.unscheduled.discard(k)
            self.alloc[k] = j + 1
            self.starts[k] = start
            inc = self.cost[k][j]
            self.inhouse_cost += inc

        elif kind == OUTSOURCE:
            k = int(action[1])
            self.unscheduled.discard(k)
            self.alloc[k] = 0
            inc = self.out_cost[k]
            self.outsource_cost += inc
            self.n_outsourced += 1

        else:  # WAIT: unit step on j*
            self.q[self.jstar] = self.t + 1
            inc = 0

        self.total_cost += inc
        self.history.append((action, inc))
        return inc, self.is_done()

    # ------------------------------------------------------------ solutions
    def solution(self):
        """Solver-compatible: alloc 1..m in-house / 0 outsourced,
        starts -1 for outsourced."""
        return list(self.alloc), list(self.starts)

    def verify_solution(self):
        """Independent audit of the delivered solution. Raises on violation."""
        assert self.is_done(), "solution incomplete"
        assert all(a is not None for a in self.alloc), "job never served"
        per_machine = {j: [] for j in range(self.m)}
        total = 0
        for k in range(self.n):
            if self.alloc[k] == 0:
                assert self.starts[k] == -1
                total += self.out_cost[k]
                continue
            j = self.alloc[k] - 1
            s = self.starts[k]
            assert s >= self.rho[k], f"job {k} starts {s} before release"
            assert s + self.tau[k][j] <= self.eps[k], \
                f"job {k} misses deadline on M{j+1}"
            total += self.cost[k][j]
            per_machine[j].append((s, s + self.tau[k][j], k))
        for j, iv in per_machine.items():
            iv.sort()
            for (s1, e1, k1), (s2, _, k2) in zip(iv, iv[1:]):
                assert e1 <= s2, f"overlap on M{j+1}: {k1} and {k2}"
        assert total == self.total_cost, \
            f"cost accounting {total} != {self.total_cost}"
        return True


# ---------------------------------------------------------------------------
# Driving a fixed target solution through the env's own actions
# ---------------------------------------------------------------------------
def semi_active_starts(rho, tau, alloc_map, starts_map, q0=None, m=None):
    """Left-shift within each machine's fixed job order. EXPLICIT UTILITY ONLY:
    not applied by replay_solution unless canonical="semi_active" is requested.

    alloc_map: {job: machine 1..m, or 0 for outsourced}
    starts_map: {job: start}   q0: per-machine time already committed.
    Only moves starts earlier, so deadlines survive; cost here is start-time
    independent, so the objective is untouched.
    """
    m = m or max((a for a in alloc_map.values() if a), default=0)
    q0 = list(q0) if q0 is not None else [0] * m
    out = {}
    for j in range(1, m + 1):
        seq = sorted((k for k, a in alloc_map.items() if a == j),
                     key=lambda k: (starts_map[k], k))
        free = q0[j - 1]
        for k in seq:
            s = max(rho[k], free)
            out[k] = s
            free = s + tau[k][j - 1]
    return out


class PlanDriver:
    """Emits the legal env actions that realise a fixed target solution.

    Used both for expert replay (target = a whole MIP/CP optimum, from reset)
    and as the CP-lookahead policy's incumbent (target = a residual CP plan,
    from the current state). One code path, so the two cannot drift apart.

    The driver reads expert data only to choose among legal actions; it never
    mutates q, t or U. Its only state is the plan: `head_j` (first job of
    machine j's expert sequence still in U) is a function of U, so the driver
    is Markov and a trajectory is reproducible from (q, U) alone.

    Rule, evaluated in order at every step (Sec.2):
      0. canonical outsourcing (Sec.3): if any expert-outsourced job is due,
         emit the one with the smallest (d_k, k); positives = all due ones.
      1. due dispatch: D = {(k, j): k = head_j, legal(k, j),
         max(q_j, r_k) == starts[k]}; emit the smallest
         (d_k - starts[k] - p_kj, c_kj, k, j) -- a feature-visible key --
         positives = D.
      2. otherwise, if in-house work is pending, emit ("wait",). It is legal:
         T = min_j starts[head_j] > t (else that head would be due) and
         T <= d_k - p_kj <= T_alive for the alive pair (head, j). If the
         invariant q_j <= starts[head_j] is violated the plan is inconsistent
         with the state and None is returned (never an illegal tuple).
      3. otherwise outsource the remaining expert-outsourced jobs by (d_k, k);
         positives = all remaining.
    The invariant q_j <= starts[head_j] holds throughout a consistent plan:
    waits raise q_{j*} by one toward the smallest pending start, and a dispatch
    sets q_j to a completion that precedes the successor's start; so rule 1
    fires for every in-house job exactly at its expert start.

    canonical="plan_safe" (20 Sept 2026) replaces rule 1 by
      1'. plan-safe dispatch: D = {(k, j) : alloc*(k) = j, legal(k, j), and the
          remaining planned jobs of machine j other than k, left-shifted in
          planned order after k finishes, all meet their deadlines}; emit the
          smallest (d_k - start - p_kj, c_kj, k, j) with start = max(q_j, r_k);
          positives = D (the whole plan-safe set).
      2'. otherwise, if in-house work is pending, ("wait",): with a feasible
          plan and no plan-safe dispatch, every released head would have been
          plan-safe (the plan itself is the witness), so the head of j* is
          unreleased and a unit step of q_{j*} toward a release >= t + 1
          changes no planned start -- the wait cannot break the plan.
    The invariant is then "the remaining plan is left-shift feasible from the
    current q", checked by _validate at construction and re-checked before
    every wait. Start times are not tracked; the order within a machine is
    the semi-active order of the expert starts, used only as the planned
    sequence.
    """

    def __init__(self, env, alloc_map, starts_map, canonical="raw",
                 outsource_timing="latest"):
        assert canonical in CANONICALS, f"unknown canonical {canonical!r}"
        assert outsource_timing in OUTSOURCE_TIMINGS, \
            f"unknown outsource_timing {outsource_timing!r}"
        self.canonical = canonical
        self.outsource_timing = outsource_timing
        self.alloc_map = {as_int(k): as_int(a) for k, a in alloc_map.items()}
        inhouse = {k: as_int(starts_map[k]) for k, a in self.alloc_map.items()
                   if a != 0}
        if canonical in ("semi_active", "plan_safe"):
            inhouse = semi_active_starts(env.rho, env.tau, self.alloc_map,
                                         inhouse, q0=env.q, m=env.m)
        self.target = inhouse
        self.seqs = {j: sorted((k for k, a in self.alloc_map.items() if a == j),
                               key=lambda k: (self.target[k], k))
                     for j in range(1, env.m + 1)}
        self.outsourced = sorted(k for k, a in self.alloc_map.items() if a == 0)
        self.valid = self._validate(env)

    # ------------------------------------------------------------ the plan
    def _validate(self, env):
        """A plan is consistent with `env`'s current state iff every planned
        job is still unserved, every in-house start respects the committed
        machine time, the release and the deadline, and no machine sequence
        overlaps. Inconsistent plans make next_action() return None.
        plan_safe has no start times to respect: its condition is that every
        machine's remaining planned sequence is left-shift feasible from q."""
        for k, a in self.alloc_map.items():
            if k not in env.unscheduled or not (0 <= a <= env.m):
                return False
        if self.canonical == "plan_safe":
            return all(self._tail_feasible(env, j, env.q[j - 1], skip=None)
                       for j in self.seqs)
        for j, seq in self.seqs.items():
            free = env.q[j - 1]
            for k in seq:
                s = self.target[k]
                if s < max(free, env.rho[k]) or s + env.tau[k][j - 1] > env.eps[k]:
                    return False
                free = s + env.tau[k][j - 1]
        return True

    def _tail_feasible(self, env, j, free, skip):
        """plan_safe: can machine j's remaining planned jobs (those still in
        U, in planned order, except `skip`) be left-shifted from time `free`
        and all meet their deadlines? Left-shift in planned order is a
        sufficient condition (the planned order is itself a witness whenever
        the plan is feasible), so a True is never wrong."""
        jj = j - 1
        for k in self.seqs[j]:
            if k == skip or k not in env.unscheduled:
                continue
            s = max(free, env.rho[k])
            if s + env.tau[k][jj] > env.eps[k]:
                return False
            free = s + env.tau[k][jj]
        return True

    def plan_safe_set(self, env):
        """plan_safe rule 1': every (dispatch, k, j) with k planned on j, legal
        now, and the rest of j's planned sequence still feasible after it."""
        out = []
        for j in self.seqs:
            jj = j - 1
            for k in self.seqs[j]:
                if k not in env.unscheduled or not env.can_dispatch(k, jj):
                    continue
                finish = max(env.q[jj], env.rho[k]) + env.tau[k][jj]
                if self._tail_feasible(env, j, finish, skip=k):
                    out.append((DISPATCH, k, jj))
        return out

    def head(self, j, env):
        """First job of machine j's (1-based) expert sequence still in U."""
        for k in self.seqs[j]:
            if k in env.unscheduled:
                return k
        return None

    def pending_inhouse(self, env):
        return any(self.head(j, env) is not None for j in self.seqs)

    # ----------------------------------------------------------- decisions
    def _inhouse_decision(self, env):
        """Rules 1 and 2. Returns (action, positives) or (None, ()) when there
        is no in-house work left, or ("inconsistent", ()) when the plan has
        drifted from the state."""
        if self.canonical == "plan_safe":
            return self._inhouse_decision_plan_safe(env)
        due = []
        for j in self.seqs:
            k = self.head(j, env)
            if k is None:
                continue
            jj = j - 1
            if env.can_dispatch(k, jj) and \
                    max(env.q[jj], env.rho[k]) == self.target[k]:
                due.append((DISPATCH, k, jj))
        if due:
            def key(a):
                _, k, jj = a
                return (env.eps[k] - self.target[k] - env.tau[k][jj],
                        env.cost[k][jj], k, jj)
            return min(due, key=key), tuple(due)
        if not self.pending_inhouse(env):
            return None, ()
        for j in self.seqs:
            k = self.head(j, env)
            if k is not None and env.q[j - 1] > self.target[k]:
                return "inconsistent", ()
        if not env.is_legal(WAIT_ACTION):
            return "inconsistent", ()
        return WAIT_ACTION, (WAIT_ACTION,)

    def _inhouse_decision_plan_safe(self, env):
        """Rules 1' and 2' of the plan_safe canonical (class docstring)."""
        safe = self.plan_safe_set(env)
        if safe:
            def key(a):
                _, k, jj = a
                start = max(env.q[jj], env.rho[k])
                return (env.eps[k] - start - env.tau[k][jj], env.cost[k][jj], k, jj)
            return min(safe, key=key), tuple(safe)
        if not self.pending_inhouse(env):
            return None, ()
        # no plan-safe dispatch but in-house work pending: the plan must still
        # be feasible from q (else it has drifted), and then every pending
        # head is unreleased, so a unit wait is legal (a release is pending)
        # and harmless (no planned start moves).
        if not all(self._tail_feasible(env, j, env.q[j - 1], skip=None)
                   for j in self.seqs):
            return "inconsistent", ()
        if not env.is_legal(WAIT_ACTION):
            return "inconsistent", ()
        return WAIT_ACTION, (WAIT_ACTION,)

    def _due_outsources(self, env, inhouse_action):
        """Rule 0 / Sec.3: the expert-outsourced jobs due at this state."""
        rem = [k for k in self.outsourced if k in env.unscheduled]
        if not rem:
            return []
        if inhouse_action is None:
            return rem                       # rule 3: nothing else to do
        if self.outsource_timing == "late":
            return [k for k in rem if env.is_dead(k)]
        if self.outsource_timing == "early":
            return [k for k in rem if env.is_dead(k) or env.rho[k] <= env.t]
        # latest: dead now, or legally dispatchable now and not after a*
        q_after = list(env.q)
        if inhouse_action[0] == DISPATCH:
            _, k1, j1 = inhouse_action
            q_after[j1] = max(env.q[j1], env.rho[k1]) + env.tau[k1][j1]
        else:
            q_after[env.jstar] = env.t + 1
        due = []
        for k in rem:
            if env.is_dead(k):
                due.append(k)
                continue
            if not any(env.can_dispatch(k, j) for j in range(env.m)):
                continue
            alive_after = any(max(q_after[j], env.rho[k]) + env.tau[k][j]
                              <= env.eps[k] for j in range(env.m))
            if not alive_after:
                due.append(k)
        return due

    def _decide_full(self, env):
        """(action, positives, inhouse_action, inhouse_positives). The last
        two are rule 1/2's own verdict (the due set D when a dispatch is
        due), which the replay report counts even when rule 0 pre-empts it.
        action is None on an inconsistent or finished plan."""
        if not self.valid or env.is_done():
            return None, (), None, ()
        inhouse, inhouse_pos = self._inhouse_decision(env)
        if inhouse == "inconsistent":
            return None, (), None, ()
        due = self._due_outsources(env, inhouse)
        if due:
            acts = tuple((OUTSOURCE, k) for k in
                         sorted(due, key=lambda k: (env.eps[k], k)))
            return acts[0], acts, inhouse, inhouse_pos
        if inhouse is None:
            return None, (), None, ()
        return inhouse, inhouse_pos, inhouse, inhouse_pos

    def _decide(self, env):
        """(action, positives); action None on an inconsistent or finished plan."""
        act, pos, _, _ = self._decide_full(env)
        return act, pos

    def next_action(self, env):
        """The action realising the target from `env`'s current state, or None
        if the plan does not prescribe a legal action here. None rather than an
        exception so an online policy can simply discard an unusable cached
        plan; replay_solution turns it into a hard failure, which is where it
        must be one."""
        act, _ = self._decide(env)
        if act is not None and not env.is_legal(act):
            return None
        return act

    def positives(self, env):
        """Plan-consistent set for the action next_action() would emit
        (contains it). Empty when next_action() is None."""
        act, pos = self._decide(env)
        if act is None or not env.is_legal(act):
            return ()
        return pos


def _drive(env, alloc, starts, canonical, outsource_timing, max_steps,
           record):
    """Shared loop behind replay_solution and extract_trajectory."""
    assert canonical in CANONICALS, f"unknown canonical {canonical!r}"
    env.reset()
    alloc = [as_int(a) for a in alloc]
    starts = [as_int(s) for s in starts]
    assert len(alloc) == len(starts) == env.n, "alloc/starts length != n"
    alloc_map = {k: alloc[k] for k in range(env.n)}
    starts_map = {k: starts[k] for k in range(env.n)}
    driver = PlanDriver(env, alloc_map, starts_map, canonical=canonical,
                        outsource_timing=outsource_timing)
    assert driver.valid, (
        "expert plan is inconsistent: a start violates release, deadline or "
        "machine order, or the assignment is out of range")
    target = driver.target
    starts_free = canonical == "plan_safe"
    # event times of the FINAL schedule: 0, every release, every in-house
    # completion. A dispatch starting elsewhere carries solver-arbitrary idle
    # that only unit waits can reproduce (the Sec.0 ~91 % figure). Under
    # plan_safe the final starts are only known at the end, so the count is
    # taken after the loop from the realised schedule.
    event_times = {0} | set(env.rho) | {
        target[k] + env.tau[k][alloc[k] - 1] for k in target}
    dispatch_starts = []

    trace, records = [], []
    n_wait = n_idle_intervals = n_discretionary = 0
    n_dispatch = n_nonevent = n_dispatch_multi = 0
    n_out_dead = n_out_legal_dispatch = n_out_root = 0
    n_ge2_due = n_disp_legal_outstar = n_wait_legal_outstar = 0
    prev_wait = False
    limit = max_steps if max_steps is not None else \
        (max(env.eps) + max(env.rho) + 2) * env.m + 2 * env.n + 10
    while not env.is_done():
        assert len(trace) < limit, "replay did not terminate"
        act, positives, inhouse, inhouse_pos = driver._decide_full(env)
        assert act is not None, (
            "expert schedule not replayable: the plan prescribes no action at "
            "this state (a start it cannot reach, or an inconsistent plan)")
        assert env.is_legal(act), f"replay produced illegal {act!r}"
        assert act in positives, "emitted action missing from its positives"
        if record:
            records.append(dict(q=tuple(env.q),
                                unsched=tuple(sorted(env.unscheduled)),
                                action=act, positives=positives))
        kind = act[0]
        # Label-structure counters (Sec.0 / Sec.3 of the design document):
        # |D| >= 2 is counted at EVERY state from rule 1's own verdict, so the
        # gap between "states with two simultaneous due heads" and "dispatch
        # labels that are multi-positive" is exactly the states where rule 0
        # (a due outsource) pre-empted the dispatch.
        if inhouse is not None and inhouse[0] == DISPATCH and len(inhouse_pos) >= 2:
            n_ge2_due += 1
        # an alive, legally dispatchable expert-outsourced job in the state is
        # the negative that carries the outsource-vs-dispatch contrast
        legal_outstar = any(env.can_dispatch(k, j) for k in driver.outsourced
                            if k in env.unscheduled for j in range(env.m))
        if kind == WAIT:
            n_wait += 1
            if not prev_wait:
                n_idle_intervals += 1
            n_wait_legal_outstar += legal_outstar
            # A wait taken while some dispatch was legal is DISCRETIONARY: the
            # expert left a machine idle although it could have loaded it. A
            # non-delay decoder cannot express those; waits with no legal
            # dispatch are the ordinary idle transition every decoder has, so
            # the two are counted apart or the evidence is inflated.
            if any(env.can_dispatch(k, j) for k in env.eligible
                   for j in range(env.m)):
                n_discretionary += 1
        elif kind == DISPATCH:
            n_dispatch += 1
            n_dispatch_multi += len(positives) >= 2
            n_disp_legal_outstar += legal_outstar
            _, k, j = act
            start = max(env.q[j], env.rho[k])
            dispatch_starts.append(start)
            if not starts_free and start not in event_times:
                n_nonevent += 1
        else:
            k = act[1]
            if env.is_dead(k):
                n_out_dead += 1
            if any(env.can_dispatch(k, j) for j in range(env.m)):
                n_out_legal_dispatch += 1
            # root = no machine has been loaded or stepped yet (q == 0)
            if not any(env.q):
                n_out_root += 1
        prev_wait = kind == WAIT
        env.step(act)
        trace.append(act)

    env.verify_solution()
    replay_alloc, replay_starts = env.solution()
    assert replay_alloc == alloc, "replay changed the assignment"
    if starts_free:
        assert all(replay_starts[k] >= 0 for k in target), \
            "a planned in-house job was not dispatched"
        realised_events = {0} | set(env.rho) | {
            replay_starts[k] + env.tau[k][alloc[k] - 1] for k in target}
        n_nonevent = sum(1 for s in dispatch_starts if s not in realised_events)
    else:
        assert all(replay_starts[k] == target[k] for k in target), \
            "replay did not hit the expert start times"
    assert env.total_cost == expert_cost(alloc, env.cost, env.out_cost), \
        "replayed cost != expert cost"
    report = dict(trace=trace, cost=env.total_cost,
                  n_outsourced=env.n_outsourced,
                  starts_exact=not starts_free, assignment_exact=True,
                  n_wait=n_wait, n_idle_intervals=n_idle_intervals,
                  n_discretionary_waits=n_discretionary,
                  n_dispatch_total=n_dispatch,
                  n_dispatch_nonevent_start=n_nonevent,
                  n_outsource_at_dead=n_out_dead,
                  n_outsource_with_legal_dispatch=n_out_legal_dispatch,
                  n_dispatch_multi_positive=n_dispatch_multi,
                  n_states_ge2_due_heads=n_ge2_due,
                  n_dispatch_with_legal_outstar=n_disp_legal_outstar,
                  n_wait_with_legal_outstar=n_wait_legal_outstar,
                  n_outsource_at_root=n_out_root)
    return records, report


def replay_solution(env, alloc, starts, canonical="raw",
                    outsource_timing="latest", max_steps=None):
    """Drive `alloc`/`starts` through the env's own legal actions and assert
    the exact-replay contract: same assignment, same cost, and -- for
    canonical="raw" / "semi_active" -- the same start for every in-house job
    (the raw expert starts, or their semi-active left shift). Under
    canonical="plan_safe" start times are free (assignment_exact=True,
    starts_exact=False). Raises AssertionError otherwise.

    Report keys: trace, cost, n_outsourced, starts_exact, assignment_exact
    (always True on return), n_wait (unit waits), n_idle_intervals (maximal runs of consecutive
    waits), n_discretionary_waits (a dispatch was legal when the wait was
    taken), n_dispatch_total, n_dispatch_nonevent_start (dispatch starts that
    are neither 0, a release time nor an in-house completion of the final
    schedule), n_outsource_at_dead, n_outsource_with_legal_dispatch, and the
    label-structure counters n_dispatch_multi_positive (dispatch labels with
    |D| >= 2), n_states_ge2_due_heads (states of any label kind at which
    rule 1 found >= 2 legal due heads), n_dispatch_with_legal_outstar /
    n_wait_with_legal_outstar (labels whose state holds an expert-outsourced
    job with a legal dispatch) and n_outsource_at_root (outsource labels at
    q == 0).
    """
    _, report = _drive(env, alloc, starts, canonical, outsource_timing,
                       max_steps, record=False)
    return report


def extract_trajectory(env, alloc, starts, canonical="raw",
                       outsource_timing="latest"):
    """Exact replay that also records every visited state: a list of dicts
    with q (tuple), unsched (sorted tuple), action, positives (tuple of
    tuples), plus the replay report. t, E, j*, masks and features are
    recomputed from (q, unsched) downstream."""
    return _drive(env, alloc, starts, canonical, outsource_timing,
                  max_steps=None, record=True)


def _inst_field(inst, *names):
    for nm in names:
        if nm in inst:
            return inst[nm]
    raise KeyError(f"instance arrays lack any of {names}")


def verify_trajectory(inst_arrays, records, alloc, starts, cost):
    """Re-step recorded states through a fresh PMSCostEnv and assert: each
    recorded (q, unsched) is the env's state, the action is legal, every
    positive is legal, the action is among its positives, and the terminal
    alloc / in-house starts / cost match. `inst_arrays` uses either the env
    layout (rho, eps, tau, cost, out_cost) or the record layout (r, d, tau,
    cost, e)."""
    env = PMSCostEnv(_inst_field(inst_arrays, "rho", "r"),
                     _inst_field(inst_arrays, "eps", "d"),
                     inst_arrays["tau"], inst_arrays["cost"],
                     _inst_field(inst_arrays, "out_cost", "e"))
    for i, rec in enumerate(records):
        assert not env.is_done(), f"record {i} after termination"
        assert tuple(env.q) == tuple(rec["q"]), f"record {i}: q drifted"
        assert tuple(sorted(env.unscheduled)) == tuple(rec["unsched"]), \
            f"record {i}: unscheduled set drifted"
        act = tuple(rec["action"])
        positives = tuple(tuple(p) for p in rec["positives"])
        assert env.is_legal(act), f"record {i}: illegal action {act!r}"
        assert act in positives, f"record {i}: action not in positives"
        assert all(env.is_legal(p) for p in positives), \
            f"record {i}: illegal positive"
        env.step(act)
    assert env.is_done(), "records end before the episode does"
    env.verify_solution()
    got_alloc, got_starts = env.solution()
    alloc = [as_int(a) for a in alloc]
    assert got_alloc == alloc, "trajectory alloc != expert"
    assert all(got_starts[k] == as_int(starts[k]) for k in range(env.n)
               if alloc[k] != 0), "trajectory starts != expert"
    assert env.total_cost == cost, f"trajectory cost {env.total_cost} != {cost}"
    return True


def expert_cost(alloc, cost, out_cost):
    """Cost of an (alloc) solution, independent of the env -- for cross-checks."""
    total = 0
    for k, a in enumerate(alloc):
        total += out_cost[k] if a == 0 else cost[k][a - 1]
    return total
