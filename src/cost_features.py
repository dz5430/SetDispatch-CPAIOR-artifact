# -*- coding: utf-8 -*-
"""
Feature blocks and legal masks for the cost-trained SetDispatch policy
(COST_SETDISPATCH_DESIGN.md v2, Sec. 6 and Appendix A).

Two implementations of the same functions live here on purpose: a numpy
version that builds one state at a time (label extraction, rollout, tests)
and a torch version, `materialize_raw_features`, that builds a whole (n, m)
bucket of states on the GPU from raw integer arrays (the raw-tensor dataset
path inherited from `train_dynamic_unrelated.py`). The tests hold them to
1e-5 agreement on every block and on the masks, so anything that is a
reduction "over U", "over alive pairs" or "over legal pairs" in one is the
identically-masked reduction in the other. This module imports nothing from
`pms_cost_env`; the env-parity test lives in test_cost_features.py.

PREDICATES (Sec. 1, one definition shared with the env and the label driver)
    t        = min_j q_j ;  j* = argmin_j q_j, lowest index on ties
    start_kj = max(q_j, r_k) ;  slack_kj = d_k - start_kj - p_kj  (signed)
    alive(k, j) := k in U and slack_kj >= 0          RELEASE NOT REQUIRED
    legal(k, j) := alive(k, j) and r_k <= t          == env.can_dispatch == pair_mask
    dead(k)     := k in U and no j with alive(k, j)
    T_alive     := max{ d_k - p_kj : alive(k, j) }   (None if no alive pair)
    nxt         := min({r_k : k in U, r_k > t} u {q_j : q_j > t})   (None if empty)
    T_wait      := max of the defined ones of {T_alive, nxt}; None if neither
    wait legal  := U nonempty and T_wait is not None and t + 1 <= T_wait
Aliveness ignores release deliberately: an unreleased job whose window can
still be met on some machine is alive (count > 0, dead = 0). Gating alive on
release was a bug the design review caught -- it would have flagged every
future release as dead and made "wait for it" (the counterexample of
pms_cost_env.py: A r=0 d=10 p=(4,20), B r=1 d=2 p=(1,20), c=2/7, e=10,
optimum 4 by waiting, 12 non-delay) look like a wait toward nothing.
The terminal state (U empty) has no legal action at all, so `wait` is False
there even when some q_j > t still defines an event.

NORMALISATION (Sec. 6)
    time_scale  = max(d_max, sum_k min_j p_kj / m, 1)       time quantities
    money_scale = max(max_k e_k, 1)                          monetary quantities
    mean_p      = mean of all n*m p_kj (static) ; p_bar = mean over U x J
                  of p_kj (dynamic; falls back to mean_p when U is empty)
Quantities in time units (q, slack, waits, workloads) divide by time_scale;
quantities in money units (c, e, savings, savings rates, regrets) divide by
money_scale. Dimensionless ratios, fractions, ranks and flags are formed from
the raw integers and NOT rescaled; every `max(1, .)` clamp is applied in raw
units. `p_kj / min_j p_kj` and `c_kj / p_kj` need no clamp because processing
times are positive integers (asserted).

AVERAGE RANKS. `rank01` is the masked average rank
    (cnt_less + 0.5 * (cnt_eq - 1)) / max(1, count - 1),
0.5 when count <= 1, 0 on masked-out entries, written as ONE broadcast
comparison expression that the torch version mirrors literally. The source's
argsort(argsort(x)) breaks ties by sort order, which differs between numpy
and torch (and between CPU and GPU), and is meaningless on the zero-release
half of the stock where every r_k = 0 and p_kj ties across machines are
common. Ranks of integer-valued quantities use tol = 0 (exact in float32);
ranks of float-derived quantities (the savings rate) use tol = 1e-6 * scale.
For the same reason no feature depends on an argmin/argmax tie order: the
cheapest alive machine is selected with the unique key c_kj * m + j, the
alternative regret uses a sorted two-smallest trick, and the best-machine
fraction credits every machine that attains a job's minimum.

EMPTY-SET CONVENTIONS (all explicit, all tested)
    no alive pair for k     cheap_slack -1, best_feas_sav 0, alive count 0
    A_j empty               competing workload 0, window pressure 0, exclusive load 0
    no alive pair at all    ATC 0, savings-weighted ATC 0, residual load 0,
                            wait horizon 0
    no legal pair           savings-rate rank 0 everywhere
    all-zero cost matrix    machine cost_rate 0 (0 / max(., EPS)), not 0/0
    no event                nxt - t = 0, has_event 0
    F empty                 forfeit_regret_max/sum 0, killed_count 0
    U empty                 p_bar = mean_p, ranks among U all 0, |E| = 0
Per-job / per-pair features of served jobs (k not in U) are computed by the
same formulas (they are masked out of every head by U / pair_mask); the only
place U enters a per-job formula is the alive predicate itself.

Column order is fixed by the *_NAMES lists below; both implementations stack
in exactly that order and the tests assert len(NAMES) == N_*.
"""

import os
import numpy as np
import torch

# ------------------------------------------------------------- constants
N_JOB_STATIC = 14
N_JOB_DYN = 7
N_JOB = N_JOB_STATIC + N_JOB_DYN
N_EDGE = 16
N_MACH = 15
N_STATE = 15
N_OUT = 8
FEATURE_VERSION = os.environ.get("COST_FEATURES", "v2")
assert FEATURE_VERSION in ("v2", "v3slack"), "unknown COST_FEATURES"
ATC_K = 2.0
EPS = 1e-9
_BIG = 1e9          # "no alternative" cost; exactly representable in float32

JOB_STATIC_NAMES = [
    "z_r", "z_d", "z_avg_p", "z_min_p", "z_spread", "z_window_avg",
    "z_window_min",                                  # 7 z-scored per instance
    "rank_r", "rank_d", "e", "best_savings", "best_savings_rate",
    "static_feasible_frac", "rank_best_savings",
]
JOB_DYN_NAMES = [
    "released", "alive_frac", "best_slack", "cheap_slack", "time_to_release",
    "dead", "best_feas_sav",
]
EDGE_NAMES = [
    "p_over_mean_p", "p_over_min_p", "rank_p_over_machines",
    "mach_avg_rel_gap", "machine_wait", "start_minus_t", "finish", "slack",
    "atc",                                            # 9 retained
    "c", "savings", "savings_rate", "alt_penalty", "alt_regret",
    "sav_atc", "rank_savings_rate_legal",             # 7 new
]
MACH_NAMES = [
    "q", "q_minus_t", "idle", "rank_q", "col_avg_p", "col_min_p", "col_max_p",
    "col_sd_p", "best_machine_frac",                  # 9 retained
    "workload", "window_pressure", "cost_rate", "alive_job_frac", "is_jstar",
    "exclusive_load",                                 # 6 new
]
STATE_NAMES = [
    "t", "eligible_frac", "unsched_frac", "done_frac", "idle_frac",
    "remaining_exposure", "recoverable_savings", "residual_load",
    "dead_frac", "wait_horizon", "next_event_gap", "has_event",
    "forfeit_regret_max", "forfeit_regret_sum", "killed_count",
]
OUT_NAMES = [
    "e", "best_feas_sav", "dead", "released", "alive_frac", "best_slack",
    "rank_best_savings_U", "rank_best_feas_sav_U",
]

assert len(JOB_STATIC_NAMES) == N_JOB_STATIC, "JOB_STATIC_NAMES out of sync"
assert len(JOB_DYN_NAMES) == N_JOB_DYN, "JOB_DYN_NAMES out of sync"
assert len(EDGE_NAMES) == N_EDGE, "EDGE_NAMES out of sync"
assert len(MACH_NAMES) == N_MACH, "MACH_NAMES out of sync"
assert len(STATE_NAMES) == N_STATE, "STATE_NAMES out of sync"
assert len(OUT_NAMES) == N_OUT, "OUT_NAMES out of sync"

if FEATURE_VERSION == "v3slack":
    JOB_DYN_NAMES += ["min_slack_k", "energy_share_k", "relief_k"]
    MACH_NAMES += [f"exclusive_slack_bin_{k}" for k in range(8)]
    STATE_NAMES += [f"pooled_slack_bin_{k}" for k in range(8)] + ["min_slack", "n_tight", "neg_slack_total"]
    N_JOB_DYN += 3
    N_JOB += 3
    N_MACH += 8
    N_STATE += 11


# ------------------------------------------------------- input coercion
def _arrays(r, d, tau, cost, e):
    r = np.asarray(r, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    n, m = tau.shape
    assert r.shape == d.shape == e.shape == (n,), "r, d, e must be (n,)"
    assert cost.shape == (n, m), "cost must be (n, m)"
    assert np.all(tau >= 1), "processing times must be positive integers"
    assert np.all(cost >= 0) and np.all(e >= 0), "costs must be non-negative"
    return r, d, tau, cost, e


def unsched_mask(unsched, n):
    """Bool (n,) mask from either a bool (n,) mask or a collection of integer
    job indices. Nothing else: a bool list is a mask (never the indices 0/1),
    and a float 0/1 vector is refused rather than read as job indices."""
    a = np.asarray(unsched if isinstance(unsched, np.ndarray) else list(unsched))
    if a.size == 0:                       # an empty list has no dtype of its own
        return np.zeros(n, dtype=bool)
    if a.dtype == bool:
        assert a.shape == (n,), "unsched mask must be (n,)"
        return a.copy()
    assert a.dtype.kind in "iu", \
        "unsched must be integer job indices or a bool (n,) mask"
    mask = np.zeros(n, dtype=bool)
    idx = a.reshape(-1)
    assert np.all((idx >= 0) & (idx < n)), "job index out of range"
    mask[idx] = True
    return mask


# ---------------------------------------------------------------- scales
def scales(r, d, tau, e):
    """Per-instance scales of Sec. 6."""
    tau = np.asarray(tau, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    n, m = tau.shape
    assert np.all(tau >= 1), "processing times must be positive integers"
    time_scale = max(float(d.max()), float(tau.min(axis=1).sum()) / m, 1.0)
    money_scale = max(float(e.max()), 1.0)
    mean_p = float(tau.mean())
    return dict(time_scale=time_scale, money_scale=money_scale, mean_p=mean_p)


# ---------------------------------------------------------------- rank01
def rank01(x, mask=None, tol=0.0):
    """Masked average rank in [0, 1] along the last axis (see module doc)."""
    x = np.asarray(x, dtype=np.float64)
    mask = np.ones(x.shape, dtype=bool) if mask is None else np.asarray(mask, bool)
    assert mask.shape == x.shape, "mask must match x"
    tol = np.asarray(tol, dtype=np.float64)
    if tol.ndim:
        tol = tol.reshape(tol.shape + (1, 1))
    # diff[..., i, j] = x_j - x_i ; the ONE comparison expression mirrored in torch
    diff = x[..., None, :] - x[..., :, None]
    valid = mask[..., None, :]
    cnt_less = np.sum((diff < -tol) & valid, axis=-1)
    cnt_eq = np.sum((np.abs(diff) <= tol) & valid, axis=-1)
    count = mask.sum(axis=-1, keepdims=True)
    rank = (cnt_less + 0.5 * (cnt_eq - 1)) / np.maximum(1, count - 1)
    rank = np.where(count <= 1, 0.5, rank)
    return np.where(mask, rank, 0.0).astype(np.float32)


def _torch_rank01(x, mask=None, tol=0.0):
    """Literal torch mirror of rank01 along the last dim (batch dims lead)."""
    mask = torch.ones_like(x, dtype=torch.bool) if mask is None else mask
    if torch.is_tensor(tol) and tol.ndim:
        tol = tol.reshape(tol.shape + (1, 1))
    diff = x[..., None, :] - x[..., :, None]
    valid = mask[..., None, :]
    cnt_less = ((diff < -tol) & valid).sum(dim=-1)
    cnt_eq = ((diff.abs() <= tol) & valid).sum(dim=-1)
    count = mask.sum(dim=-1, keepdim=True)
    rank = (cnt_less + 0.5 * (cnt_eq - 1)) / (count - 1).clamp_min(1)
    rank = torch.where(count <= 1, torch.full_like(rank, 0.5), rank)
    return torch.where(mask, rank, torch.zeros_like(rank)).to(x.dtype)


# ------------------------------------------------------------ predicates
def alive_matrix(r, d, tau, q, unsched):
    """alive(k, j) := k in U and max(q_j, r_k) + p_kj <= d_k  (bool (n, m))."""
    r = np.asarray(r, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    U = unsched_mask(unsched, len(r))
    return U[:, None] & (np.maximum(q[None, :], r[:, None]) + tau <= d[:, None])


def _wait_legal(r, d, tau, q, U, alive, t):
    """Sec. 1 WAIT rule from T_alive and the next event; False when U empty."""
    has_alive = alive.any()
    T_alive = float(np.max(np.where(alive, d[:, None] - tau, -np.inf))) \
        if has_alive else None
    cands = np.concatenate([r[U & (r > t)], q[q > t]])
    nxt = float(cands.min()) if cands.size else None
    defined = [v for v in (T_alive, nxt) if v is not None]
    if not defined or not U.any():
        return False
    return t + 1 <= max(defined)


def legal_masks(r, d, tau, q, unsched, t=None):
    """(pair (n,m) bool, out (n,) bool, wait bool) == PMSCostEnv.legal_masks()."""
    r = np.asarray(r, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    U = unsched_mask(unsched, len(r))
    t = float(q.min()) if t is None else float(t)
    alive = alive_matrix(r, d, tau, q, U)
    pair = alive & (r <= t)[:, None]
    return pair, U.copy(), bool(_wait_legal(r, d, tau, q, U, alive, t))


# ------------------------------------------------ shared numpy intermediates
class _Core:
    """Everything the dynamic blocks share, computed once per state."""

    def __init__(self, r, d, tau, cost, e, q, unsched, sc):
        r, d, tau, cost, e = _arrays(r, d, tau, cost, e)
        n, m = tau.shape
        q = np.asarray(q, dtype=np.float64)
        assert q.shape == (m,), "q must be (m,)"
        U = unsched_mask(unsched, n)
        self.n, self.m = n, m
        self.r, self.d, self.tau, self.cost, self.e, self.q, self.U = \
            r, d, tau, cost, e, q, U
        self.ts = float(sc["time_scale"])
        self.ms = float(sc["money_scale"])
        self.mean_p = float(sc["mean_p"])
        self.t = float(q.min())
        self.jstar = int(np.argmin(q))            # first minimum = lowest index
        self.start = np.maximum(q[None, :], r[:, None])
        self.finish = self.start + tau
        self.slack = d[:, None] - self.finish
        self.alive = U[:, None] & (self.slack >= 0)
        self.released = r <= self.t
        self.legal = self.alive & self.released[:, None]
        self.n_alive = self.alive.sum(axis=1)
        self.has_alive = self.n_alive > 0
        self.dead = U & ~self.has_alive
        self.n_U = int(U.sum())
        self.p_bar = float(tau[U].mean()) if self.n_U else self.mean_p
        self.wait = _wait_legal(r, d, tau, q, U, self.alive, self.t)
        # per-job money quantities (raw units)
        self.best_sav = e - cost.min(axis=1)
        self.feas_sav = np.where(self.alive, e[:, None] - cost, -np.inf)
        self.best_feas_sav = np.where(self.has_alive, self.feas_sav.max(axis=1), 0.0)
        # savings rate (money), alternative regret (money), both raw
        self.rate = (e[:, None] - cost) / tau * self.mean_p
        ca = np.where(self.alive, cost, _BIG)
        s = np.sort(np.concatenate([ca, np.full((n, 1), _BIG)], axis=1), axis=1)
        min1, min2 = s[:, :1], s[:, 1:2]
        alt = np.where(ca == min1, min2, min1)       # min over alive j' != j
        self.alt_regret = np.minimum(e[:, None], alt) - cost
        self.best_slack = np.clip(self.slack.max(axis=1) / self.ts, -1.0, 1.0)


def static_job_features(r, d, tau, cost, e, sc):
    r, d, tau, cost, e = _arrays(r, d, tau, cost, e)
    n, m = tau.shape
    ts, ms, mean_p = float(sc["time_scale"]), float(sc["money_scale"]), \
        float(sc["mean_p"])
    avg_p = tau.mean(axis=1)
    min_p = tau.min(axis=1)
    spread = tau.max(axis=1) - min_p
    z = np.stack([r, d, avg_p, min_p, spread, d - r - avg_p, d - r - min_p],
                 axis=1) / ts
    z = (z - z.mean(axis=0, keepdims=True)) / (z.std(axis=0, keepdims=True) + 1e-8)
    best_sav = e - cost.min(axis=1)
    best_rate = ((e[:, None] - cost) / tau * mean_p).max(axis=1)
    feas_frac = ((d - r)[:, None] >= tau).sum(axis=1) / m
    feats = np.concatenate([
        z,
        np.stack([rank01(r), rank01(d), e / ms, best_sav / ms, best_rate / ms,
                  feas_frac, rank01(best_sav)], axis=1),
    ], axis=1).astype(np.float32)
    assert feats.shape == (n, N_JOB_STATIC)
    return feats


def _dynamic_job(c):
    n, m = c.n, c.m
    key = np.where(c.alive, c.cost * m + np.arange(m)[None, :], _BIG)
    cheap_j = np.argmin(key, axis=1)             # unique key: no tie order
    cheap_slack = np.where(c.has_alive, c.slack[np.arange(n), cheap_j] / c.ts, -1.0)
    feats = np.stack([
        c.released.astype(np.float64),
        c.n_alive / m,
        c.best_slack,
        cheap_slack,
        np.maximum(0.0, c.r - c.t) / c.ts,
        c.dead.astype(np.float64),
        c.best_feas_sav / c.ms,
    ], axis=1).astype(np.float32)
    assert feats.shape == (n, 7)
    return feats


def _edge(c):
    n, m = c.n, c.m
    tau, cost, e = c.tau, c.cost, c.e
    min_p = tau.min(axis=1, keepdims=True)
    mach_avg = tau.mean(axis=0, keepdims=True)
    decay = np.exp(-np.maximum(0.0, c.slack) / (ATC_K * c.p_bar))
    atc_raw = (1.0 / tau) * decay * c.alive
    atc_max = atc_raw.max()
    atc = atc_raw / atc_max if atc_max > 0 else np.zeros_like(atc_raw)
    sav_raw = np.maximum(0.0, c.rate) * decay * c.alive
    sav_max = sav_raw.max()
    sav_atc = sav_raw / sav_max if sav_max > 0 else np.zeros_like(sav_raw)
    rank_rate = rank01(c.rate.reshape(-1), mask=c.legal.reshape(-1),
                       tol=1e-6 * c.ms).reshape(n, m)
    feats = np.stack([
        tau / c.mean_p,
        tau / min_p,
        rank01(tau),
        (mach_avg - tau) / mach_avg,
        np.broadcast_to(np.maximum(0.0, c.q - c.t)[None, :] / c.ts, (n, m)),
        (c.start - c.t) / c.ts,
        c.finish / c.ts,
        c.slack / c.ts,
        atc,
        cost / c.ms,
        (e[:, None] - cost) / c.ms,
        c.rate / c.ms,
        (cost - cost.min(axis=1, keepdims=True)) / c.ms,
        c.alt_regret / c.ms,
        sav_atc,
        rank_rate,
    ], axis=2).astype(np.float32)
    assert feats.shape == (n, m, N_EDGE)
    return feats


def _machine(c):
    m = c.m
    tau = c.tau
    col_avg = tau.mean(axis=0)
    avg_max = col_avg.max()
    best_frac = (tau == tau.min(axis=1, keepdims=True)).mean(axis=0)
    workload = (tau * c.alive).sum(axis=0)
    n_alive_j = c.alive.sum(axis=0)
    D_j = np.where(c.alive, c.d[:, None], -np.inf).max(axis=0)
    pressure = np.where(n_alive_j > 0,
                        np.log1p(workload / np.maximum(1.0, np.where(n_alive_j > 0, D_j, 0.0) - c.q)),
                        0.0)
    cost_rate = (c.cost / tau).mean(axis=0)   # over its max; EPS keeps 0/0 at 0
    exclusive = (tau * (c.alive & (c.n_alive == 1)[:, None])).sum(axis=0)
    feats = np.stack([
        c.q / c.ts,
        np.maximum(0.0, c.q - c.t) / c.ts,
        (c.q <= c.t).astype(np.float64),
        rank01(c.q),
        col_avg / avg_max,
        tau.min(axis=0) / avg_max,
        tau.max(axis=0) / avg_max,
        tau.std(axis=0) / avg_max,
        best_frac,
        workload / c.ts,
        pressure,
        cost_rate / max(float(cost_rate.max()), EPS),
        n_alive_j / max(1, c.n_U),
        (np.arange(m) == c.jstar).astype(np.float64),
        exclusive / c.ts,
    ], axis=1).astype(np.float32)
    assert feats.shape == (m, 15)
    return feats


def _state(c):
    n, m = c.n, c.m
    U, e = c.U, c.e
    n_E = int((U & c.released).sum())
    any_alive = bool(c.has_alive.any())
    T_alive = float(np.max(np.where(c.alive, c.d[:, None] - c.tau, -np.inf))) \
        if any_alive else c.t
    cands = np.concatenate([c.r[U & (c.r > c.t)], c.q[c.q > c.t]])
    nxt = float(cands.min()) if cands.size else c.t
    min_alive_p = np.where(c.alive, c.tau, np.inf).min(axis=1)
    if any_alive:
        residual = min_alive_p[c.has_alive].sum() / \
            (m * max(1.0, c.d[c.has_alive].max() - c.t))
    else:
        residual = 0.0
    js = c.jstar
    F = c.legal[:, js] & (c.slack[:, js] == 0)
    regret = np.maximum(0.0, c.alt_regret[:, js]) * F
    killed = (F & (c.n_alive == 1)).sum()
    feats = np.array([
        c.t / c.ts,
        n_E / n,
        c.n_U / n,
        1.0 - c.n_U / n,
        (c.q <= c.t).mean(),
        e[U].sum() / max(1.0, e.sum()),
        np.maximum(0.0, c.best_feas_sav[U]).sum()
        / max(c.ms, np.maximum(0.0, c.best_sav).sum()),
        residual,
        c.dead.sum() / max(1, c.n_U),
        (T_alive - c.t) / c.ts,
        (nxt - c.t) / c.ts,
        float(cands.size > 0),
        regret.max() / c.ms,             # regret is all-zero when F is empty
        regret.sum() / c.ms,
        killed / n,
    ], dtype=np.float32)
    assert feats.shape == (15,)
    return feats


def _outsource(c):
    feats = np.stack([
        c.e / c.ms,
        c.best_feas_sav / c.ms,
        c.dead.astype(np.float64),
        c.released.astype(np.float64),
        c.n_alive / c.m,
        c.best_slack,
        rank01(c.best_sav, mask=c.U),
        rank01(c.best_feas_sav, mask=c.U),
    ], axis=1).astype(np.float32)
    assert feats.shape == (c.n, N_OUT)
    return feats


def dynamic_job_features(r, d, tau, cost, e, q, unsched, sc):
    if FEATURE_VERSION == "v3slack":
        return build_state(r,d,tau,cost,e,q,unsched,sc)["job_dyn"]
    return _dynamic_job(_Core(r, d, tau, cost, e, q, unsched, sc))


def edge_features(r, d, tau, cost, e, q, unsched, sc):
    return _edge(_Core(r, d, tau, cost, e, q, unsched, sc))


def machine_features(r, d, tau, cost, e, q, unsched, sc):
    if FEATURE_VERSION == "v3slack":
        return build_state(r,d,tau,cost,e,q,unsched,sc)["mach_u"]
    return _machine(_Core(r, d, tau, cost, e, q, unsched, sc))


def state_features(r, d, tau, cost, e, q, unsched, sc):
    if FEATURE_VERSION == "v3slack":
        return build_state(r,d,tau,cost,e,q,unsched,sc)["state"]
    return _state(_Core(r, d, tau, cost, e, q, unsched, sc))


def outsource_features(r, d, tau, cost, e, q, unsched, sc):
    return _outsource(_Core(r, d, tau, cost, e, q, unsched, sc))


def build_state(r, d, tau, cost, e, q, unsched, sc, static=None):
    """All blocks, masks, j* and t for one state; `static` may be cached."""
    c = _Core(r, d, tau, cost, e, q, unsched, sc)
    if static is None:
        static = static_job_features(c.r, c.d, c.tau, c.cost, c.e, sc)
    assert static.shape == (c.n, N_JOB_STATIC), "bad cached static block"
    dyn = _dynamic_job(c)
    result = dict(
        job_static=static, job_dyn=dyn,
        job_x=np.concatenate([static, dyn], axis=1),
        edge_e=_edge(c), mach_u=_machine(c), state=_state(c), out_f=_outsource(c),
        pair_mask=c.legal, out_mask=c.U.copy(), wait_mask=bool(c.wait),
        alive=c.alive, jstar=c.jstar, t=c.t,
    )
    if FEATURE_VERSION == "v3slack":
        from cost_slack_features import slack_numpy
        job,mach,state=slack_numpy(c.r,c.d,c.tau,c.q,c.U,c.ts)
        result["job_dyn"]=np.concatenate([dyn,job],axis=1)
        result["job_x"]=np.concatenate([result["job_x"],job],axis=1)
        result["mach_u"]=np.concatenate([result["mach_u"],mach],axis=1)
        result["state"]=np.concatenate([result["state"],state])
    return result


# ------------------------------------------------------------------ torch
def materialize_raw_features(batch):
    """Torch mirror of build_state for one (n, m) bucket; see Appendix A."""
    r = batch["raw_r"]
    dtype = r.dtype
    d = batch["raw_d"].to(dtype)
    tau = batch["raw_tau"].to(dtype)
    cost = batch["raw_cost"].to(dtype)
    e = batch["raw_e"].to(dtype)
    q = batch["raw_q"].to(dtype)
    U = batch["unsched"] > 0.5
    ts = batch["time_scale"].to(dtype)
    ms = batch["money_scale"].to(dtype)
    mean_p = batch["mean_p"].to(dtype)
    B, n, m = tau.shape
    assert batch["job_static"].shape == (B, n, N_JOB_STATIC), "bad job_static"
    Uf = U.to(dtype)
    ts3, ms3 = ts[:, None, None], ms[:, None, None]
    ar_m = torch.arange(m, device=tau.device)

    # --- predicates (Sec. 1)
    t = q.amin(dim=1)
    jstar = torch.where(q == t[:, None], ar_m[None, :], m).amin(dim=1)
    start = torch.maximum(q[:, None, :], r[:, :, None])
    finish = start + tau
    slack = d[:, :, None] - finish
    alive = U[:, :, None] & (slack >= 0)
    released = r <= t[:, None]
    legal = alive & released[:, :, None]
    alive_f = alive.to(dtype)
    n_alive = alive_f.sum(dim=2)
    has_alive = n_alive > 0
    dead = U & ~has_alive
    n_U = Uf.sum(dim=1)
    any_alive = has_alive.any(dim=1)
    neg_inf = torch.full_like(slack, -float("inf"))
    T_alive = torch.where(alive, d[:, :, None] - tau, neg_inf).amax(dim=(1, 2))
    rel_cands = torch.where(U & (r > t[:, None]), r, torch.full_like(r, float("inf")))
    q_cands = torch.where(q > t[:, None], q, torch.full_like(q, float("inf")))
    nxt = torch.minimum(rel_cands.amin(dim=1), q_cands.amin(dim=1))
    has_event = torch.isfinite(nxt)
    T_wait = torch.maximum(torch.where(any_alive, T_alive, torch.full_like(t, -float("inf"))),
                           torch.where(has_event, nxt, torch.full_like(t, -float("inf"))))
    wait = (any_alive | has_event) & (n_U > 0) & (t + 1 <= T_wait)

    # --- shared money / time quantities (raw units)
    p_bar = torch.where(n_U > 0, (tau * Uf[:, :, None]).sum(dim=(1, 2)) / (n_U.clamp_min(1) * m),
                        mean_p)
    best_sav = e - cost.amin(dim=2)
    feas_sav = torch.where(alive, e[:, :, None] - cost, neg_inf).amax(dim=2)
    best_feas_sav = torch.where(has_alive, feas_sav, torch.zeros_like(feas_sav))
    rate = (e[:, :, None] - cost) / tau * mean_p[:, None, None]
    ca = torch.where(alive, cost, torch.full_like(cost, _BIG))
    s = torch.sort(torch.cat([ca, torch.full((B, n, 1), _BIG, dtype=dtype,
                                              device=tau.device)], dim=2), dim=2).values
    min1, min2 = s[:, :, :1], s[:, :, 1:2]
    alt = torch.where(ca == min1, min2, min1)
    alt_regret = torch.minimum(e[:, :, None], alt) - cost
    best_slack = (slack.amax(dim=2) / ts[:, None]).clamp(-1.0, 1.0)

    # --- job, dynamic
    key = torch.where(alive, cost * m + ar_m[None, None, :].to(dtype),
                      torch.full_like(cost, _BIG))
    cheap_j = key.argmin(dim=2)
    cheap_slack = torch.gather(slack, 2, cheap_j[:, :, None]).squeeze(2) / ts[:, None]
    cheap_slack = torch.where(has_alive, cheap_slack, torch.full_like(cheap_slack, -1.0))
    job_dyn = torch.stack([
        released.to(dtype),
        n_alive / m,
        best_slack,
        cheap_slack,
        (r - t[:, None]).clamp_min(0.0) / ts[:, None],
        dead.to(dtype),
        best_feas_sav / ms[:, None],
    ], dim=2)

    # --- edge
    min_p = tau.amin(dim=2, keepdim=True)
    mach_avg = tau.mean(dim=1, keepdim=True)
    decay = torch.exp(-slack.clamp_min(0.0) / (ATC_K * p_bar[:, None, None]))
    atc_raw = tau.reciprocal() * decay * alive_f
    atc_max = atc_raw.amax(dim=(1, 2), keepdim=True)
    atc = torch.where(atc_max > 0, atc_raw / atc_max, torch.zeros_like(atc_raw))
    sav_raw = rate.clamp_min(0.0) * decay * alive_f
    sav_max = sav_raw.amax(dim=(1, 2), keepdim=True)
    sav_atc = torch.where(sav_max > 0, sav_raw / sav_max, torch.zeros_like(sav_raw))
    rank_rate = _torch_rank01(rate.reshape(B, n * m), mask=legal.reshape(B, n * m),
                              tol=1e-6 * ms).reshape(B, n, m)
    q_wait = (q - t[:, None]).clamp_min(0.0)
    edge_e = torch.stack([
        tau / mean_p[:, None, None],
        tau / min_p,
        _torch_rank01(tau),
        (mach_avg - tau) / mach_avg,
        (q_wait / ts[:, None])[:, None, :].expand(B, n, m),
        (start - t[:, None, None]) / ts3,
        finish / ts3,
        slack / ts3,
        atc,
        cost / ms3,
        (e[:, :, None] - cost) / ms3,
        rate / ms3,
        (cost - cost.amin(dim=2, keepdim=True)) / ms3,
        alt_regret / ms3,
        sav_atc,
        rank_rate,
    ], dim=3)

    # --- machine
    col_avg = tau.mean(dim=1)
    avg_max = col_avg.amax(dim=1, keepdim=True)
    best_frac = (tau == min_p).to(dtype).mean(dim=1)
    workload = (tau * alive_f).sum(dim=1)
    n_alive_j = alive_f.sum(dim=1)
    D_j = torch.where(alive, d[:, :, None], neg_inf).amax(dim=1)
    D_j = torch.where(n_alive_j > 0, D_j, torch.zeros_like(D_j))
    pressure = torch.where(n_alive_j > 0,
                           torch.log1p(workload / (D_j - q).clamp_min(1.0)),
                           torch.zeros_like(workload))
    cost_rate = (cost / tau).mean(dim=1)
    exclusive = (tau * (alive & (n_alive == 1)[:, :, None]).to(dtype)).sum(dim=1)
    idle = (q <= t[:, None]).to(dtype)
    mach_u = torch.stack([
        q / ts[:, None],
        q_wait / ts[:, None],
        idle,
        _torch_rank01(q),
        col_avg / avg_max,
        tau.amin(dim=1) / avg_max,
        tau.amax(dim=1) / avg_max,
        tau.std(dim=1, unbiased=False) / avg_max,
        best_frac,
        workload / ts[:, None],
        pressure,
        cost_rate / cost_rate.amax(dim=1, keepdim=True).clamp_min(EPS),
        n_alive_j / n_U.clamp_min(1.0)[:, None],
        (ar_m[None, :] == jstar[:, None]).to(dtype),
        exclusive / ts[:, None],
    ], dim=2)

    # --- state
    n_E = (U & released).to(dtype).sum(dim=1)
    min_alive_p = torch.where(alive, tau, torch.full_like(tau, float("inf"))).amin(dim=2)
    res_num = torch.where(has_alive, min_alive_p, torch.zeros_like(min_alive_p)).sum(dim=1)
    d_alive_max = torch.where(has_alive, d, torch.full_like(d, -float("inf"))).amax(dim=1)
    residual = torch.where(any_alive,
                           res_num / (m * (d_alive_max - t).clamp_min(1.0)),
                           torch.zeros_like(t))
    idx_js = jstar[:, None, None].expand(B, n, 1)
    legal_js = torch.gather(legal, 2, idx_js).squeeze(2)
    slack_js = torch.gather(slack, 2, idx_js).squeeze(2)
    regret_js = torch.gather(alt_regret, 2, idx_js).squeeze(2)
    F = legal_js & (slack_js == 0)
    regret = regret_js.clamp_min(0.0) * F.to(dtype)
    killed = (F & (n_alive == 1)).to(dtype).sum(dim=1)
    state = torch.stack([
        t / ts,
        n_E / n,
        n_U / n,
        1.0 - n_U / n,
        idle.mean(dim=1),
        (e * Uf).sum(dim=1) / e.sum(dim=1).clamp_min(1.0),
        (best_feas_sav.clamp_min(0.0) * Uf).sum(dim=1)
        / torch.maximum(ms, best_sav.clamp_min(0.0).sum(dim=1)),
        residual,
        dead.to(dtype).sum(dim=1) / n_U.clamp_min(1.0),
        torch.where(any_alive, T_alive - t, torch.zeros_like(t)) / ts,
        torch.where(has_event, nxt - t, torch.zeros_like(t)) / ts,
        has_event.to(dtype),
        regret.amax(dim=1) / ms,
        regret.sum(dim=1) / ms,
        killed / n,
    ], dim=1)

    # --- outsource head
    out_f = torch.stack([
        e / ms[:, None],
        best_feas_sav / ms[:, None],
        dead.to(dtype),
        released.to(dtype),
        n_alive / m,
        best_slack,
        _torch_rank01(best_sav, mask=U),
        _torch_rank01(best_feas_sav, mask=U),
    ], dim=2)

    batch["job_x"] = torch.cat([batch["job_static"].to(dtype), job_dyn], dim=2)
    batch["edge_e"] = edge_e
    batch["mach_u"] = mach_u
    batch["state"] = state
    batch["out_f"] = out_f
    batch["pair_mask"] = legal
    batch["out_mask"] = U
    batch["wait_mask"] = wait
    batch["jstar"] = jstar.long()
    batch["t"] = t
    if FEATURE_VERSION == "v3slack":
        from cost_slack_features import slack_torch
        if 'slack_job' in batch:
            job,mach,extra_state=(batch[k].to(dtype) for k in ('slack_job','slack_mach','slack_state'))
        else:
            job,mach,extra_state=slack_torch(r,d,tau,q,U,ts)
        batch["job_x"]=torch.cat([batch["job_x"],job],2)
        batch["mach_u"]=torch.cat([batch["mach_u"],mach],2)
        batch["state"]=torch.cat([batch["state"],extra_state],1)
    return batch
