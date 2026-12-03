# -*- coding: utf-8 -*-
"""
Cost-trained SetDispatch policy: model, flat action encoding, multi-positive
imitation loss, trajectory dataset, bucketed batching and batched rollout
(COST_SETDISPATCH_DESIGN.md v2, Sec. 4-5 and Appendix A).

ARCHITECTURE (Sec. 5). `ResidualBlock`, `AttentionPool` and `DeepSetsEncoder`
are copied verbatim from the source trainer of the IJOC line,
    Parallel machine scheduling/Cluster/SetDispatch-Related-Unrelated-PMS/
    src/train_dynamic_unrelated.py  (WaitAwarePairDispatchPolicy, line 513),
whose architecture and code are reused here, not its weights. Retained from
that policy: the two DeepSets encoders (jobs, machines), the pair scorer
`pair_mlp([job_h_k, mach_h_j, edge_e_kj, state])` and the single wait logit.
Changed: the wait head reads `wait_mlp([job_g, mach_g, mach_h_{j*}, state])`
because WAIT is now a unit step on j* (pms_cost_env Sec. 1), so the embedding
of the machine that would idle is what the decision is about. Added: an
outsource head `out_mlp([job_h_k, job_g, mach_g, state, out_f_k])` per job,
because outsourcing is an action of this problem (cost e_k, consumes no
capacity, legal for every unserved job), not a forced fallback. Head input
widths follow from the Sec. 6 constants of cost_features and are asserted
against them, so a feature-block change cannot silently misalign a head.

FLAT ACTION VECTOR (Sec. 4). For an (n, m) state the logits are one vector of
length n*m + n + 1:
    index(dispatch k, j) = k*m + j     index(outsource k) = n*m + k     index(wait) = n*m + n
Illegal entries are set to -1e4 (the source's convention; exactly
representable in float16, so it survives AMP). Batches are bucketed by (n, m)
(`BucketBatchSampler`), which keeps the source's raw-tensor GPU feature path
(`cost_features.materialize_raw_features`) valid without machine-axis padding.

MULTI-POSITIVE LOSS (Sec. 4). 24,737 of the 60,078 dispatch labels on the
1,199 local n=60 optima (41.2 %) sit at states where two or more machines
have a job due at exactly its expert start (measured by
`audit_exact_replay_60.py`'s `n_dispatch_multi_positive` counter, canonical
raw / outsource_timing latest; the design document's Sec.0 draft figure of
26,918 / 44.8 % was not reproducible by any project script -- see
verification round 1 -- and is superseded here by the measured value; a
related but larger count, "states of any label kind with >= 2 legal due
heads" = 26,653, is `n_states_ge2_due_heads`); which one is emitted first is
a pure convention, and replaying with the opposite convention reproduces
every optimum. A single-target cross-entropy would punish the policy for a
choice that does not exist, so each state carries the positive set P(s) from
`PlanDriver.positives` (all due dispatches, all due outsources, {wait}):
    L_CE   = logsumexp(z[legal]) - logsumexp(z[P])
    anchor = max_{a in P} z_a ;  others = legal \\ P
    L_rank = sum_{b in others} max(0, margin - (anchor - z_b)) / max(1, |others|)
    L      = L_CE + lam_rank * L_rank          (lam_rank 0.2, margin 1.0 as in the source)
both averaged over the states of the batch (the source normalised its ranking
term by the batch-wide count of negatives; Sec. 4 writes the per-state form,
which is what is implemented). Top-1 counts a hit iff argmax_{legal} z is in
P. Every legal dispatch of a job in a due-outsource set stays in `others`:
that contrast IS the outsourcing decision, and under the default `latest`
outsourcing rule 11,858 of 11,862 outsource labels have one in the softmax.

DATASET. `TrajectoryDataset` consumes the records of make_cost_labels.py:
raw integer arrays plus the stored (q, unsched, action, positives) of every
state; t, j*, the legal masks and every feature are recomputed from (q, U)
on the GPU by `materialize_raw_features`. The dataset refuses records whose
decoder_version is not the current pms_cost_env.DECODER_VERSION, records whose
canonical is not in pms_cost_env.LABEL_CANONICALS (raw | semi_active |
plan_safe -- all three admissible since 20 Sept 2026; the pilot used raw), a
mix of canonicals or of splits, and the `evaluation_smoke` split unless
`allow_smoke=True` (the 1,199 local optima are evaluation data, Sec. 10).
Each item carries a per-state `weight` (1.0, or `wait_weight` for WAIT
states) that `multi_positive_loss(..., weights=)` applies as a weighted mean
-- the control arm that keeps raw labels but shrinks the WAIT gradient mass. At every state it asserts that every stored
positive is legal under cost_features.legal_masks -- the same predicate the
GPU path uses -- so a label the policy could not take is caught before it is
trained on.

ROLLOUT. `rollout` steps every chosen action through `PMSCostEnv.step`, which
asserts legality; features are built per state with
`cost_features.build_state` (numpy, static block cached per instance) and
batched over the instances of one (n, m) bucket; the argmax is taken over the
legal set explicitly, not by trusting the -1e4 fill; every delivered solution
is audited by `verify_solution` before it is reported.
"""

import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import cost_features as cf
from pms_cost_env import (DECODER_VERSION, DISPATCH, LABEL_CANONICALS, OUTSOURCE, WAIT,
                          WAIT_ACTION, PMSCostEnv)

ILLEGAL_LOGIT = -1e4
SMOKE_SPLIT = "evaluation_smoke"

# feature-block widths this model is built against (asserted at construction)
FEATURE_DIMS = dict(N_JOB=cf.N_JOB, N_EDGE=cf.N_EDGE, N_MACH=cf.N_MACH,
                    N_STATE=cf.N_STATE, N_OUT=cf.N_OUT, version=cf.FEATURE_VERSION)


# ------------------------------------------------------------ flat actions
def n_flat_actions(n, m):
    return n * m + n + 1


def action_to_index(action, n, m):
    """Sec. 4 layout: dispatches k*m + j, outsources n*m + k, wait n*m + n."""
    kind = action[0]
    if kind == DISPATCH:
        _, k, j = action
        assert 0 <= k < n and 0 <= j < m, f"dispatch index out of range {action!r}"
        return int(k) * m + int(j)
    if kind == OUTSOURCE:
        k = action[1]
        assert 0 <= k < n, f"outsource index out of range {action!r}"
        return n * m + int(k)
    assert action == WAIT_ACTION, f"unknown action {action!r}"
    return n * m + n


def index_to_action(idx, n, m):
    idx = int(idx)
    assert 0 <= idx < n_flat_actions(n, m), f"flat index {idx} out of range"
    if idx < n * m:
        return (DISPATCH, idx // m, idx % m)
    if idx < n * m + n:
        return (OUTSOURCE, idx - n * m)
    return WAIT_ACTION


def flat_mask_numpy(pair, out, wait):
    """(n, m) pair mask, (n,) outsource mask, wait flag -> flat bool vector."""
    pair = np.asarray(pair, dtype=bool)
    out = np.asarray(out, dtype=bool)
    return np.concatenate([pair.reshape(-1), out, np.array([bool(wait)])])


def flat_legal_mask(batch):
    """Flat (B, n*m+n+1) bool legal mask from the batch's pair/out/wait masks
    (as materialize_raw_features or the rollout builder leaves them)."""
    pair = batch["pair_mask"].bool()
    out = batch["out_mask"].bool()
    wait = batch["wait_mask"].bool()
    return torch.cat([pair.flatten(1), out, wait[:, None]], dim=1)


# ------------------------------------------------ source blocks (verbatim)
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class AttentionPool(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, mask):
        bsz, n_items, dim = x.shape
        q = self.q(x).view(bsz, n_items, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(bsz, n_items, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(bsz, n_items, self.heads, self.head_dim).transpose(1, 2)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        score = score.masked_fill(mask[:, None, None, :] == 0, -1e4)
        attn = torch.softmax(score, dim=-1)
        pooled = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_items, dim)
        pooled = self.out(pooled)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (pooled * mask.unsqueeze(-1)).sum(dim=1) / denom


class DeepSetsEncoder(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2, heads=8):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), ResidualBlock(hidden, dropout),
            ResidualBlock(hidden, dropout),
        )
        self.pool = AttentionPool(hidden, heads=heads)
        self.post = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), ResidualBlock(hidden, dropout),
        )

    def forward(self, x, mask):
        h = self.phi(x)
        g = self.pool(h, mask)
        return self.post(h + g.unsqueeze(1)), g


# ------------------------------------------------------------------ model
class CostSetDispatchPolicy(nn.Module):
    """Sec. 5: pair head (retained), outsource head (new), wait head with
    mach_h_{j*} (changed). forward(batch) -> flat logits (B, n*m + n + 1)."""

    def __init__(self, hidden=128, dropout=0.2, heads=8, forced_head=False):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.hidden, self.dropout, self.heads = hidden, dropout, heads
        self.job_enc = DeepSetsEncoder(cf.N_JOB, hidden, dropout, heads)
        self.mach_enc = DeepSetsEncoder(cf.N_MACH, hidden, dropout, heads)
        # head widths of Sec. 5, spelled out so a constant change is visible
        pair_in = 2 * hidden + cf.N_EDGE + cf.N_STATE
        out_in = 3 * hidden + cf.N_STATE + cf.N_OUT
        wait_in = 3 * hidden + cf.N_STATE
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            ResidualBlock(hidden, dropout), ResidualBlock(hidden, dropout),
            nn.Linear(hidden, 1),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(out_in, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            ResidualBlock(hidden, dropout),
            nn.Linear(hidden, 1),
        )
        self.wait_mlp = nn.Sequential(
            nn.Linear(wait_in, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            ResidualBlock(hidden, dropout),
            nn.Linear(hidden, 1),
        )
        self.forced_head = bool(forced_head)
        if self.forced_head:
            self.forced_mlp = nn.Sequential(nn.Linear(out_in,hidden),nn.LayerNorm(hidden),
                nn.GELU(),nn.Dropout(dropout),ResidualBlock(hidden,dropout),nn.Linear(hidden,1))

    def config(self):
        result=dict(hidden=self.hidden, dropout=self.dropout, heads=self.heads)
        if self.forced_head:result['forced_head']=True
        return result

    def forward(self, batch, return_forced=False):
        job_x, mach_u = batch["job_x"], batch["mach_u"]
        edge_e, state, out_f = batch["edge_e"], batch["state"], batch["out_f"]
        pair_mask = batch["pair_mask"].bool()
        out_mask = batch["out_mask"].bool()
        wait_mask = batch["wait_mask"].bool()
        jstar = batch["jstar"].long()
        B, n, _ = job_x.shape
        m = mach_u.shape[1]
        assert job_x.shape[2] == cf.N_JOB and edge_e.shape == (B, n, m, cf.N_EDGE)
        assert mach_u.shape[2] == cf.N_MACH and state.shape == (B, cf.N_STATE)
        assert out_f.shape == (B, n, cf.N_OUT), "bad out_f block"

        job_mask = out_mask.to(job_x.dtype)               # job_mask = U (Sec. 5)
        mach_mask = torch.ones(B, m, dtype=job_x.dtype, device=job_x.device)
        job_h, job_g = self.job_enc(job_x, job_mask)
        mach_h, mach_g = self.mach_enc(mach_u, mach_mask)
        hidden = job_h.shape[2]

        # pair head: [job_h_k, mach_h_j, edge_e_kj, state]
        job_b = job_h.unsqueeze(2).expand(B, n, m, hidden)
        mach_b = mach_h.unsqueeze(1).expand(B, n, m, hidden)
        state_b = state[:, None, None, :].expand(B, n, m, cf.N_STATE)
        pair_score = self.pair_mlp(
            torch.cat([job_b, mach_b, edge_e.to(job_b.dtype), state_b], dim=-1)
        ).squeeze(-1)
        pair_score = pair_score.masked_fill(~pair_mask, ILLEGAL_LOGIT)

        # outsource head: [job_h_k, job_g, mach_g, state, out_f_k]
        out_input = torch.cat([
            job_h,
            job_g.unsqueeze(1).expand(B, n, hidden),
            mach_g.unsqueeze(1).expand(B, n, hidden),
            state.unsqueeze(1).expand(B, n, cf.N_STATE),
            out_f.to(job_h.dtype),
        ], dim=-1)
        out_score = self.out_mlp(out_input).squeeze(-1)
        out_score = out_score.masked_fill(~out_mask, ILLEGAL_LOGIT)

        # wait head: [job_g, mach_g, mach_h_{j*}, state] -- WAIT acts on j*
        mach_js = mach_h.gather(1, jstar[:, None, None].expand(B, 1, hidden)).squeeze(1)
        wait_score = self.wait_mlp(
            torch.cat([job_g, mach_g, mach_js, state], dim=-1)).squeeze(-1)
        wait_score = wait_score.masked_fill(~wait_mask, ILLEGAL_LOGIT)

        logits = torch.cat([pair_score.flatten(1), out_score, wait_score[:, None]], dim=1)
        if return_forced:
            return logits,self.forced_mlp(out_input).squeeze(-1) if self.forced_head else None
        return logits


def save_checkpoint(model, path, **meta):
    """state_dict plus everything needed to rebuild the model and to refuse a
    stale one: model config, feature widths, decoder version."""
    torch.save(dict(state_dict=model.state_dict(), config=model.config(),
                    feature_dims=dict(FEATURE_DIMS),
                    decoder_version=DECODER_VERSION, meta=meta), path)


def load_checkpoint(path, device="cpu"):
    """-> (model in eval mode on `device`, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    stored_dims=dict(ckpt["feature_dims"])
    stored_dims.setdefault("version","v2")
    assert stored_dims == FEATURE_DIMS, (
        f"checkpoint feature widths {ckpt['feature_dims']} != current {FEATURE_DIMS}")
    assert ckpt["decoder_version"] == DECODER_VERSION, (
        "checkpoint was trained on labels of another decoder version")
    model = CostSetDispatchPolicy(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# ------------------------------------------------------------------- loss
def _check_masks(logits, pos_mask, legal_mask):
    z = logits.float()
    legal = legal_mask.bool()
    pos = pos_mask.bool()
    assert z.shape == legal.shape == pos.shape, "logits / masks shape mismatch"
    assert bool(legal.any(dim=1).all()), "a state has no legal action"
    assert bool(pos.any(dim=1).all()), "a state has an empty positive set"
    assert not bool((pos & ~legal).any()), "a positive is not legal"
    return z, legal, pos


def multi_positive_loss(logits, pos_mask, legal_mask, lam_rank=0.2, margin=1.0,
                        weights=None):
    """Sec. 4, per state, averaged over the batch; -> (loss, dict(ce, rank)).
    `weights` (B,) turns both means into weighted means (sum w_i x_i / sum w_i);
    None is the plain mean. Used for the wait-weight control arm; validation
    metrics are always computed unweighted."""
    z, legal, pos = _check_masks(logits, pos_mask, legal_mask)
    neg_inf = float("-inf")
    lse_legal = torch.logsumexp(z.masked_fill(~legal, neg_inf), dim=1)
    lse_pos = torch.logsumexp(z.masked_fill(~pos, neg_inf), dim=1)
    ce_per = lse_legal - lse_pos
    if weights is not None:
        w = weights.to(z.dtype)
        assert w.shape == ce_per.shape and bool((w >= 0).all()) and float(w.sum()) > 0, \
            "weights must be (B,), non-negative and not all zero"
        mean = lambda x: (x * w).sum() / w.sum()
    else:
        mean = lambda x: x.mean()
    ce = mean(ce_per)
    if lam_rank > 0:
        anchor = z.masked_fill(~pos, neg_inf).amax(dim=1)
        others = legal & ~pos
        viol = (margin - (anchor[:, None] - z)).clamp_min(0.0) * others.to(z.dtype)
        rank = mean(viol.sum(dim=1) / others.sum(dim=1).clamp_min(1))
    else:
        rank = torch.zeros((), dtype=z.dtype, device=z.device)
    return ce + lam_rank * rank, {"ce": float(ce.detach()), "rank": float(rank.detach())}


@torch.no_grad()
def top1_in_positive(logits, pos_mask, legal_mask):
    """Fraction of states whose argmax over the LEGAL set lies in P."""
    z, legal, pos = _check_masks(logits, pos_mask, legal_mask)
    choice = z.masked_fill(~legal, float("-inf")).argmax(dim=1)
    return pos.gather(1, choice[:, None]).squeeze(1).float().mean().item()


def forced_semantic_loss(logits,forced_logits,batch,forced_weight=0.5,semantic_weight=0.2,weights=None):
    """Auxiliary forcedness supervision; the B1 imitation positives are unchanged."""
    mask=batch['forced_mask'].bool()
    y=batch['forced_y'].float()
    assert not bool((mask & ~batch['out_mask'].bool()).any()), 'forced label on illegal outsource'
    assert bool(((y[mask]==0)|(y[mask]==1)).all())
    z=logits.float()
    B,n=mask.shape
    m=batch['pair_mask'].shape[2]
    w=torch.ones(B,device=z.device) if weights is None else weights.float()
    zero=z.sum()*0
    bce=zero
    if forced_weight and bool(mask.any()):
        assert forced_logits is not None, 'forced head required'
        per=torch.nn.functional.binary_cross_entropy_with_logits(forced_logits.float(),y,reduction='none')
        wm=mask.float()*w[:,None]
        bce=(per*wm).sum()/wm.sum().clamp_min(1e-9)
    unf=mask & (y==0)
    probabilities=torch.softmax(z.masked_fill(~flat_legal_mask(batch),float('-inf')),dim=1)
    mass=(probabilities[:,n*m:n*m+n]*unf).sum(1)
    labelled=mask.any(1).float()*w
    semantic=(-torch.log1p(-mass.clamp(max=1-1e-6))*labelled).sum()/labelled.sum().clamp_min(1e-9)
    return forced_weight*bce+semantic_weight*semantic,dict(forced_bce=float(bce.detach()),
        semantic=float(semantic.detach()),unforced_mass=float((mass*labelled).sum().detach()/labelled.sum().clamp_min(1e-9)))


def binary_auc(y,score):
    """Mann-Whitney AUC with average ranks for ties; NaN if one class is absent."""
    y=np.asarray(y,dtype=bool);score=np.asarray(score)
    positives=int(y.sum());negatives=len(y)-positives
    if not positives or not negatives:return float('nan')
    order=np.argsort(score,kind='stable');sorted_scores=score[order]
    starts=np.r_[0,np.flatnonzero(np.diff(sorted_scores))+1];ends=np.r_[starts[1:],len(y)]
    ranks=np.empty(len(y),dtype=float)
    for start,end in zip(starts,ends):ranks[order[start:end]]=(start+1+end)/2
    return float((ranks[y].sum()-positives*(positives+1)/2)/(positives*negatives))


# ---------------------------------------------------------------- dataset
RECORD_KEYS = ("instance_id", "pair_id", "split", "n", "m", "r", "d", "tau",
               "cost", "e", "scales", "alloc", "starts", "expert_cost",
               "canonical", "outsource_timing", "decoder_version", "states")


def record_instance(rec):
    """Env-layout instance dict (rho, eps, tau, cost, out_cost) of a record."""
    return dict(rho=[int(v) for v in rec["r"]], eps=[int(v) for v in rec["d"]],
                tau=[[int(v) for v in row] for row in rec["tau"]],
                cost=[[int(v) for v in row] for row in rec["cost"]],
                out_cost=[int(v) for v in rec["e"]])


class TrajectoryDataset(Dataset):
    """Raw-tensor states of make_cost_labels records; see module docstring."""

    def __init__(self, records, allow_smoke=False, wait_weight=1.0, forced_labels=None, dagger_weight=1.0):
        assert len(records) > 0, "no records"
        assert wait_weight >= 0, "wait_weight must be non-negative"
        for rec in records:
            missing = [k for k in RECORD_KEYS if k not in rec]
            assert not missing, f"record {rec.get('instance_id')} lacks {missing}"
            assert rec["decoder_version"] == DECODER_VERSION, (
                f"{rec['instance_id']}: labels from decoder {rec['decoder_version']!r}, "
                f"env is {DECODER_VERSION!r}; rebuild the labels")
            assert rec["canonical"] in LABEL_CANONICALS, (
                f"{rec['instance_id']}: canonical={rec['canonical']!r} is not a label "
                f"variant; admissible: {LABEL_CANONICALS}")
            assert len(rec["states"]) > 0, f"{rec['instance_id']}: empty trajectory"
        splits = {rec["split"] for rec in records}
        assert len(splits) == 1, f"records mix splits {sorted(splits)}"
        self.split = next(iter(splits))
        canonicals = {rec["canonical"] for rec in records}
        assert len(canonicals) == 1, f"records mix canonicals {sorted(canonicals)}"
        self.canonical = next(iter(canonicals))
        self.wait_weight = float(wait_weight)
        self.forced_labels = forced_labels or {}
        self.dagger_weight = float(dagger_weight)
        self.slack_cache = None
        if cf.FEATURE_VERSION == 'v3slack' and os.environ.get('COST_SLACK_CACHE'):
            import json
            from cost_slack_cache import SlackCache
            self.slack_cache = SlackCache(json.loads(os.environ['COST_SLACK_CACHE']))
        assert self.dagger_weight >= 0
        if self.split == SMOKE_SPLIT:
            assert allow_smoke, (
                f"split {SMOKE_SPLIT!r} holds EVALUATION optima; pass "
                "allow_smoke=True only for an explicit smoke run")
        timings = {rec["outsource_timing"] for rec in records}
        assert len(timings) == 1, f"records mix outsource_timing {sorted(timings)}"
        self.outsource_timing = next(iter(timings))
        self.records = records
        self.index = [(ri, si) for ri, rec in enumerate(records)
                      for si in range(len(rec["states"]))]
        self.shapes = [(int(records[ri]["n"]), int(records[ri]["m"]))
                       for ri, _ in self.index]
        self._static = {}

    def __len__(self):
        return len(self.index)

    def _arrays(self, ri):
        """Cached float32 raw arrays, scales and the static job block."""
        if ri not in self._static:
            rec = self.records[ri]
            r = np.asarray(rec["r"], dtype=np.int64)
            d = np.asarray(rec["d"], dtype=np.int64)
            tau = np.asarray(rec["tau"], dtype=np.int64)
            cost = np.asarray(rec["cost"], dtype=np.int64)
            e = np.asarray(rec["e"], dtype=np.int64)
            sc = rec["scales"]
            static = cf.static_job_features(r, d, tau, cost, e, sc)
            self._static[ri] = dict(
                r=r, d=d, tau=tau, cost=cost, e=e, sc=sc,
                raw_r=torch.from_numpy(r.astype(np.float32)),
                raw_d=torch.from_numpy(d.astype(np.float32)),
                raw_tau=torch.from_numpy(tau.astype(np.float32)),
                raw_cost=torch.from_numpy(cost.astype(np.float32)),
                raw_e=torch.from_numpy(e.astype(np.float32)),
                job_static=torch.from_numpy(static),
            )
        return self._static[ri]

    def __getitem__(self, i):
        ri, si = self.index[i]
        rec = self.records[ri]
        st = rec["states"][si]
        n, m = int(rec["n"]), int(rec["m"])
        arr = self._arrays(ri)
        q = np.asarray(st["q"], dtype=np.int64)
        assert q.shape == (m,), f"{rec['instance_id']} state {si}: q is not (m,)"
        unsched = cf.unsched_mask(st["unsched"], n)
        # the same legality predicate the GPU path applies: every stored
        # positive (and the emitted action) must be legal here
        pair, out, wait = cf.legal_masks(arr["r"], arr["d"], arr["tau"], q, unsched)
        legal = flat_mask_numpy(pair, out, wait)
        positives = [tuple(p) for p in st["positives"]]
        action = tuple(st["action"])
        assert action in positives, (
            f"{rec['instance_id']} state {si}: action {action} not in positives")
        pos = np.zeros(n_flat_actions(n, m), dtype=bool)
        for a in positives:
            idx = action_to_index(a, n, m)
            assert legal[idx], (
                f"{rec['instance_id']} state {si}: positive {a} is illegal at "
                f"q={tuple(int(v) for v in q)}")
            pos[idx] = True
        forced=st.get('forced_label',self.forced_labels.get((rec.get('record_id',rec['instance_id']),si)))
        forced_mask=np.zeros(n,dtype=bool);forced_y=np.zeros(n,dtype=np.float32)
        if forced is not None:
            forced_mask=np.asarray(forced['mask'],dtype=bool)
            forced_y=np.asarray(forced['y'],dtype=np.float32)
            assert forced_mask.shape==forced_y.shape==(n,)
            assert not np.any(forced_mask & ~out), 'forced label on illegal outsource'
        item = {
            "raw_r": arr["raw_r"], "raw_d": arr["raw_d"], "raw_tau": arr["raw_tau"],
            "raw_cost": arr["raw_cost"], "raw_e": arr["raw_e"],
            "raw_q": torch.from_numpy(q.astype(np.float32)),
            "unsched": torch.from_numpy(unsched.astype(np.float32)),
            "job_static": arr["job_static"],
            "time_scale": float(arr["sc"]["time_scale"]),
            "money_scale": float(arr["sc"]["money_scale"]),
            "mean_p": float(arr["sc"]["mean_p"]),
            "pos_mask": torch.from_numpy(pos),
            "action_index": action_to_index(action, n, m),
            "weight": (self.wait_weight if action[0] == WAIT else 1.0)*(self.dagger_weight if rec.get('source')=='dagger' else 1.0),
            "forced_mask":torch.from_numpy(forced_mask),"forced_y":torch.from_numpy(forced_y),
            "n": n, "m": m,
        }
        if self.slack_cache is not None:
            for key,value in zip(('slack_job','slack_mach','slack_state'),self.slack_cache.get(rec,si)):
                item[key]=torch.from_numpy(value)
        return item


def raw_collate(items):
    """One (n, m) bucket -> the raw batch materialize_raw_features expects,
    plus pos_mask (B, n*m+n+1) bool and the emitted action indices."""
    shapes = {(s["n"], s["m"]) for s in items}
    assert len(shapes) == 1, f"raw_collate needs one (n, m) per batch, got {sorted(shapes)}"
    n, m = next(iter(shapes))
    stack = lambda key: torch.stack([s[key] for s in items])
    f32 = lambda key: torch.tensor([s[key] for s in items], dtype=torch.float32)
    batch = {
        "raw_r": stack("raw_r"), "raw_d": stack("raw_d"), "raw_tau": stack("raw_tau"),
        "raw_cost": stack("raw_cost"), "raw_e": stack("raw_e"),
        "raw_q": stack("raw_q"), "unsched": stack("unsched"),
        "job_static": stack("job_static"),
        "time_scale": f32("time_scale"), "money_scale": f32("money_scale"),
        "mean_p": f32("mean_p"),
        "pos_mask": stack("pos_mask"),
        "action_index": torch.tensor([s["action_index"] for s in items], dtype=torch.long),
        "weight": f32("weight"),
        "forced_mask":stack("forced_mask"),"forced_y":stack("forced_y"),
        "n": n, "m": m,
    }
    if 'slack_job' in items[0]:
        for key in ('slack_job','slack_mach','slack_state'):batch[key]=stack(key)
    return batch


class BucketBatchSampler:
    """Yields index lists that never mix (n, m). Shuffles within each bucket
    and the order of batches across buckets, reseeded per epoch. Use as
    DataLoader(dataset, batch_sampler=..., collate_fn=raw_collate)."""

    def __init__(self, shapes, batch_size, shuffle=True, seed=0, drop_last=False):
        assert batch_size >= 1
        self.shapes = list(shapes)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.buckets = {}
        for i, shape in enumerate(self.shapes):
            self.buckets.setdefault(tuple(shape), []).append(i)

    def __len__(self):
        total = 0
        for idx in self.buckets.values():
            full, rem = divmod(len(idx), self.batch_size)
            total += full + (1 if rem and not self.drop_last else 0)
        return total

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for shape in sorted(self.buckets):
            idx = list(self.buckets[shape])
            if self.shuffle:
                rng.shuffle(idx)
            for s in range(0, len(idx), self.batch_size):
                chunk = idx[s:s + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


# ---------------------------------------------------------------- rollout
def _inst_arrays(inst):
    return dict(r=np.asarray(inst["rho"], dtype=np.int64),
                d=np.asarray(inst["eps"], dtype=np.int64),
                tau=np.asarray(inst["tau"], dtype=np.int64),
                cost=np.asarray(inst["cost"], dtype=np.int64),
                e=np.asarray(inst["out_cost"], dtype=np.int64))


def _feature_batch(feats, device):
    """Stack build_state dicts of one (n, m) bucket into model inputs."""
    tens = lambda key, dtype: torch.as_tensor(
        np.stack([f[key] for f in feats]), dtype=dtype, device=device)
    return {
        "job_x": tens("job_x", torch.float32), "edge_e": tens("edge_e", torch.float32),
        "mach_u": tens("mach_u", torch.float32), "state": tens("state", torch.float32),
        "out_f": tens("out_f", torch.float32),
        "pair_mask": tens("pair_mask", torch.bool), "out_mask": tens("out_mask", torch.bool),
        "wait_mask": torch.as_tensor([bool(f["wait_mask"]) for f in feats],
                                     dtype=torch.bool, device=device),
        "jstar": torch.as_tensor([int(f["jstar"]) for f in feats],
                                 dtype=torch.long, device=device),
    }


@torch.no_grad()
def rollout(model, instances, device, batch_size=256):
    """Greedy decode of `instances` (env layout dicts) in lockstep batches of
    one (n, m) bucket. Every action is stepped through PMSCostEnv.step (which
    asserts legality) and every solution passes verify_solution. Returns one
    dict per instance, in input order: cost, inhouse_cost, outsource_cost,
    n_outsourced, n_wait, n_actions, actions, alloc, starts, wall_s (the
    batch's wall clock shared equally by its instances), wall_s_batch, batch_n."""
    model.eval()
    results = [None] * len(instances)
    groups = {}
    for i, inst in enumerate(instances):
        groups.setdefault((len(inst["rho"]), len(inst["tau"][0])), []).append(i)
    for (n, m), idxs in groups.items():
        for s in range(0, len(idxs), batch_size):
            chunk = idxs[s:s + batch_size]
            t0 = time.perf_counter()
            envs = [PMSCostEnv(**instances[i]) for i in chunk]
            arrs = [_inst_arrays(instances[i]) for i in chunk]
            scs = [cf.scales(a["r"], a["d"], a["tau"], a["e"]) for a in arrs]
            statics = [cf.static_job_features(a["r"], a["d"], a["tau"], a["cost"],
                                              a["e"], sc) for a, sc in zip(arrs, scs)]
            actions = [[] for _ in chunk]
            while True:
                active = [b for b, env in enumerate(envs) if not env.is_done()]
                if not active:
                    break
                feats = [cf.build_state(arrs[b]["r"], arrs[b]["d"], arrs[b]["tau"],
                                        arrs[b]["cost"], arrs[b]["e"], envs[b].q,
                                        envs[b].unscheduled, scs[b], static=statics[b])
                         for b in active]
                batch = _feature_batch(feats, device)
                logits = model(batch).float()
                legal = flat_legal_mask(batch)
                assert bool(legal.any(dim=1).all()), "state without a legal action"
                choice = logits.masked_fill(~legal, float("-inf")).argmax(dim=1).cpu()
                for row, b in enumerate(active):
                    act = index_to_action(int(choice[row]), n, m)
                    assert envs[b].is_legal(act), f"policy chose illegal {act!r}"
                    envs[b].step(act)
                    actions[b].append(act)
            wall = time.perf_counter() - t0
            for b, i in enumerate(chunk):
                env = envs[b]
                env.verify_solution()
                alloc, starts = env.solution()
                results[i] = dict(
                    cost=env.total_cost, inhouse_cost=env.inhouse_cost,
                    outsource_cost=env.outsource_cost, n_outsourced=env.n_outsourced,
                    n_wait=sum(1 for a in actions[b] if a[0] == WAIT),
                    n_actions=len(actions[b]), actions=actions[b],
                    alloc=alloc, starts=starts,
                    wall_s=wall / len(chunk), wall_s_batch=wall, batch_n=len(chunk),
                )
    return results


# --------------------------------------------------------------- synthetic
def synthetic_instance(rng, n, m):
    """Random instance in the env layout. Like test_pms_cost_env._random_instance
    (releases up to 3n, deadlines admitting every machine at release) but with
    e_k > max_j c_kj for every job, as on the real stock (Sec. 0: 0 of 71,940
    jobs have e_k <= max_j c_kj), so that any complete schedule costs at most
    the all-outsource bound -- the invariant the rollout tests assert."""
    tau = [[rng.randint(1, 9) for _ in range(m)] for _ in range(n)]
    cost = [[rng.randint(1, 9) for _ in range(m)] for _ in range(n)]
    rho, eps = [], []
    for k in range(n):
        r = rng.randint(0, 3 * n)
        rho.append(r)
        eps.append(r + max(tau[k]) + rng.randint(0, 12))
    out_cost = [max(cost[k]) + rng.randint(1, 12) for k in range(n)]
    return dict(rho=rho, eps=eps, tau=tau, cost=cost, out_cost=out_cost)


def heuristic_expert(inst, rng, p_wait=0.25):
    """Cheap heuristic 'expert' for self-tests: outsource dead jobs, otherwise
    the cheapest legal dispatch on j*, with random unit waits (so the labels
    carry solver-style idle and wait positives), else wait toward an event,
    else outsource. -> (alloc, starts, cost); replayed exactly downstream."""
    env = PMSCostEnv(**inst)
    steps = 0
    while not env.is_done():
        dead = [k for k in sorted(env.unscheduled) if env.is_dead(k)]
        if dead:
            act = (OUTSOURCE, dead[0])
        else:
            js = env.jstar
            elig = [k for k in env.eligible if env.can_dispatch(k, js)]
            if elig and not (env.is_legal(WAIT_ACTION) and rng.random() < p_wait):
                act = (DISPATCH, min(elig, key=lambda k: (env.cost[k][js], k)), js)
            elif env.is_legal(WAIT_ACTION) and (env.next_event_time() is not None
                                                or rng.random() < p_wait):
                act = WAIT_ACTION
            elif elig:
                act = (DISPATCH, min(elig, key=lambda k: (env.cost[k][js], k)), js)
            else:
                act = (OUTSOURCE, min(env.unscheduled))
        env.step(act)
        steps += 1
        assert steps < 20000, "heuristic expert did not terminate"
    alloc, starts = env.solution()
    return alloc, starts, env.total_cost


def synthetic_records(n_inst=32, shapes=((10, 2), (8, 3)), seed=7, split="synthetic",
                      outsource_timing="latest", canonical="raw"):
    """Label records from synthetic instances and the heuristic expert,
    replayed exactly through PlanDriver by make_cost_labels.record_from_solution.
    pair_id is namespaced by `seed` (not just the within-call index i // 2): two
    calls with different seeds are different instance pools and must not share
    a pair_id, or a trainer given one call's records as train and another's as
    val would (falsely) look like a leakage violation, or -- worse, before that
    guard existed -- silently share a supposedly-held-out pair."""
    from make_cost_labels import record_from_solution
    rng = random.Random(seed)
    records = []
    for i in range(n_inst):
        n, m = shapes[i % len(shapes)]
        inst = synthetic_instance(rng, n, m)
        alloc, starts, cost = heuristic_expert(inst, rng)
        records.append(record_from_solution(
            inst, alloc, starts, cost, instance_id=f"synthetic_{seed}_{i:03d}",
            pair_id=f"synthetic_{seed}_pair_{i // 2:03d}", split=split,
            outsource_timing=outsource_timing, canonical=canonical, verify=True))
    return records


def self_test(device=None, n_steps=40, seed=7):
    """Synthetic end-to-end check of this module: index round trip, dataset
    and sampler, a short optimisation whose loss decreases, checkpoint round
    trip with identical logits, and a legal rollout no worse than all-outsource."""
    from torch.utils.data import DataLoader
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    print(f"=== SELF-TEST cost_setdispatch_policy on {device} ===")
    for n, m in ((1, 1), (3, 2), (7, 5)):
        for idx in range(n_flat_actions(n, m)):
            assert action_to_index(index_to_action(idx, n, m), n, m) == idx

    records = synthetic_records(n_inst=40, seed=seed)
    ds = TrajectoryDataset(records)
    sampler = BucketBatchSampler(ds.shapes, batch_size=64, shuffle=True, seed=seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=raw_collate)
    print(f"records={len(records)} states={len(ds)} batches/epoch={len(sampler)}")

    model = CostSetDispatchPolicy(hidden=32, dropout=0.1, heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    losses, accs = [], []
    step = 0
    while step < n_steps:
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            batch = cf.materialize_raw_features(batch)
            model.train()
            logits = model(batch)
            legal = flat_legal_mask(batch)
            loss, parts = multi_positive_loss(logits, batch["pos_mask"], legal)
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            accs.append(top1_in_positive(logits, batch["pos_mask"], legal))
            step += 1
            if step >= n_steps:
                break
    head, tail = np.mean(losses[:5]), np.mean(losses[-5:])
    print(f"loss first5={head:.4f} last5={tail:.4f} top1 first5={np.mean(accs[:5]):.3f} "
          f"last5={np.mean(accs[-5:]):.3f}")
    assert tail < head, "loss did not decrease over the synthetic run"

    import os
    import tempfile
    path = os.path.join(tempfile.mkdtemp(prefix="cost_policy_selftest_"), "ckpt.pth")
    save_checkpoint(model, path, note="self_test")
    reloaded, _ = load_checkpoint(path, device)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(batch), reloaded(batch)), "checkpoint changed the logits"
    os.remove(path)

    insts = [record_instance(rec) for rec in records[:16]]
    res = rollout(model, insts, device, batch_size=8)
    for inst, r in zip(insts, res):
        assert r["cost"] <= sum(inst["out_cost"]), "rollout worse than all-outsource"
    mean_cost = np.mean([r["cost"] for r in res])
    mean_expert = np.mean([rec["expert_cost"] for rec in records[:16]])
    print(f"rollout: mean cost {mean_cost:.1f} (heuristic expert {mean_expert:.1f}), "
          f"mean waits {np.mean([r['n_wait'] for r in res]):.1f}, "
          f"wall {sum(r['wall_s_batch'] for r in res[::8]):.2f}s")
    print("=== SELF-TEST PASSED ===")


if __name__ == "__main__":
    self_test()
