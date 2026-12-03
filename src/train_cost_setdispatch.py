# -*- coding: utf-8 -*-
"""
Trainer for the cost-trained SetDispatch policy (COST_SETDISPATCH_DESIGN.md
v2, Sec. 4-5, 10 and Appendix A), adapted from the source `train()` of
    Parallel machine scheduling/Cluster/SetDispatch-Related-Unrelated-PMS/
    src/train_dynamic_unrelated.py
Retained from it: AdamW (weight decay 1e-5) with a cosine schedule over the
epochs, AMP with a GradScaler on CUDA, gradient clipping at 1.0, the
raw-tensor GPU feature path (`cost_features.materialize_raw_features` on
the collated batch), the epoch log line and the "save on a new best" rule,
and the DGSF_*-style environment-variable configuration, renamed COST_*.
Changed: the dataset is `TrajectoryDataset` over make_cost_labels records,
batches come from `BucketBatchSampler` (one (n, m) per batch, no padding),
the loss is `multi_positive_loss` and the accuracy `top1_in_positive`
(Sec. 4), and train / val are two record lists produced by the split-first
label builder (the source split a single list by a fraction; here the split
is decided by pair_id before extraction, Sec. 7, so the trainer never
shuffles instances between splits).

CHECKPOINT SELECTION. `select_by="val_loss"` (default) keeps the epoch with
the lowest validation imitation loss, evaluated on EVERY epoch (not just the
logged ones): the loss is cheap relative to one training epoch, and always
selecting the true best avoids the earlier bug of restricting the choice to
epochs 1, log_every, 2*log_every, ..., epochs (with the default COST_LOG_EVERY
= 10, 90% of epochs were never even considered). `log_every` still controls
only how often a status LINE is printed and (for `select_by="rollout_cost"`)
how often the rollout runs; the printed "Epoch ..." rows are the same subset
`history` stores. `select_by="rollout_cost"` rolls the policy out on
`val_instances` (default: the instances of the val records) every `log_every`
epochs and keeps the lowest mean delivered cost (val loss is NOT evaluated
between logged epochs in this mode, since nothing needs it); the mean gap to
the expert cost is logged alongside when the records carry it. The rollout is
the batched greedy decode of cost_setdispatch_policy.rollout, so every action
it credits was stepped through PMSCostEnv and verified.

TRAIN/VAL DISJOINTNESS. `train()` asserts the pair_id sets of `records_train`
and `records_val` are disjoint, and likewise for instance_id: Sec. 7 makes
pair_id the leakage boundary (the label builder splits by pair_id BEFORE
extraction so both release variants of a pair stay together), and the
trainer's job is to never violate a boundary it did not draw, not merely to
assume the caller respected it. The check does not compare split NAMES
(the smoke run legitimately labels both sides "evaluation_smoke").

SMOKE GUARD. Records with split "evaluation_smoke" (the 1,199 local n=60
optima, evaluation data) are refused by TrajectoryDataset unless
allow_smoke=True (COST_ALLOW_SMOKE=1); the smoke run of Sec. 10 is the only
legitimate use. COST_SELF_TEST=1 runs the synthetic end-to-end check: a few
epochs on heuristic-expert labels, the training loss must decrease, the
checkpoint must reload to identical logits, and a rollout must run.

Environment variables (defaults in brackets):
    COST_TRAIN_PKL, COST_VAL_PKL     make_cost_labels pickles (required unless self-test)
    COST_SAVE_PATH                   checkpoint path [cost_setdispatch.pth]
    COST_EPOCHS [200]  COST_BATCH_SIZE [256]  COST_LR [1e-4]  COST_LAM_RANK [0.2]
    COST_LOG_EVERY [10]  COST_SELECT_BY [val_loss]  COST_HIDDEN [128]  COST_DROPOUT [0.2]
    COST_HEADS [8]  COST_SEED [42]  COST_NUM_WORKERS [0 on Windows, 4 elsewhere]
    COST_PREFETCH_FACTOR [4]  COST_COMPILE [0]  COST_ALLOW_SMOKE [0]
    COST_ROLLOUT_LIMIT [all val instances]  COST_ROLLOUT_BATCH [256]  COST_SELF_TEST [0]
    COST_WAIT_WEIGHT [1.0]           loss weight of WAIT-labelled states (training only)
    COST_SELECT_SEED [= COST_SEED]   seed of the stratified selection subset (fix it across
                                     seed-replication arms so they are selected on one subset)

20 SEPT 2026 (branch plan-safe-labels). Two additions after the first pilot:
  * `wait_weight` (COST_WAIT_WEIGHT): TrajectoryDataset tags every WAIT state
    with this weight and `multi_positive_loss(weights=)` takes the weighted
    mean during TRAINING only; validation loss / top-1 stay unweighted so the
    logged numbers remain comparable across arms. This is the control arm
    ("keep raw labels, shrink the WAIT gradient mass"); the label-side fix is
    the plan_safe canonical of pms_cost_env / make_cost_labels.
  * COST_ROLLOUT_LIMIT is now a STRATIFIED subset of the validation instances
    (equal shares per (m, band, release) cell parsed from the instance_id,
    fixed seed), not an order-dependent prefix -- a prefix of the val list is
    whatever order the pickle was written in and made rollout-cost selection
    depend on it. The subset is drawn once and reused at every logged epoch.
  * The checkpoint meta records `canonical` and `wait_weight`, and train/val
    records must share one canonical (a model trained on plan_safe labels
    must not be selected against raw-canonical val states).
"""

import os
import json
from pathlib import Path
import re
import random
import tempfile
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import cost_features as cf
from cost_setdispatch_policy import (BucketBatchSampler, CostSetDispatchPolicy,
                                     TrajectoryDataset, flat_legal_mask,
                                     load_checkpoint, multi_positive_loss,
                                     raw_collate, record_instance, rollout,
                                     save_checkpoint, synthetic_records,
                                     top1_in_positive)
from make_cost_labels import load_records

SELECT_BY = ("val_loss", "rollout_cost")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    return device


def _to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def _loader(ds, batch_size, shuffle, seed, num_workers, prefetch_factor, device):
    kwargs = dict(collate_fn=raw_collate, num_workers=num_workers,
                  pin_memory=device.type == "cuda",
                  persistent_workers=num_workers > 0)
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    sampler = BucketBatchSampler(ds.shapes, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(ds, batch_sampler=sampler, **kwargs)


def _epoch(model, loader, device, lam_rank, use_amp, opt=None, scaler=None,
           use_weights=False, forced_weight=0.0, semantic_weight=0.0):
    """One pass; with `opt` it trains, otherwise it evaluates under no_grad.
    Returns dict(loss, ce, rank, top1, n_batches, n_states). loss/ce/rank/top1
    are each a per-STATE mean (loss, ce, rank, top1_in_positive are themselves
    per-state means over one batch), so every contribution is weighted by its
    batch size B before the final division by n_states -- a batching scheme
    that is bucketed by (n, m) guarantees a partial batch per bucket, and an
    unweighted mean-of-batch-means would let a small partial batch outweigh a
    full one (see finding: cost_policy_dev verification round 1, batch sizes
    [32,32,32,32,32,4,...] on a 12-record synthetic split)."""
    training = opt is not None
    model.train(training)
    tot = dict(loss=0.0, ce=0.0, rank=0.0, top1=0.0, n_batches=0, n_states=0)
    from cost_setdispatch_policy import forced_semantic_loss,binary_auc
    forced_true=[];forced_scores=[];forced_bce_sum=0.;forced_count=0;mass_sum=0.;labelled_states=0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = cf.materialize_raw_features(_to_device(batch, device))
            legal = flat_legal_mask(batch)
            if training:
                opt.zero_grad(set_to_none=True)
            weights = batch["weight"] if (use_weights and "weight" in batch) else None
            with torch.autocast("cuda", enabled=use_amp):
                logits,forced_logits = model(batch,return_forced=True)
                loss, parts = multi_positive_loss(logits, batch["pos_mask"], legal, lam_rank,
                                                  weights=weights)
                if forced_weight or semantic_weight:
                    auxiliary,aux_parts=forced_semantic_loss(logits,forced_logits,batch,forced_weight,semantic_weight,weights)
                    loss=loss+auxiliary
            if forced_logits is not None:
                mask=batch['forced_mask'].bool();y=batch['forced_y'].float()
                if bool(mask.any()):
                    forced_true.extend(y[mask].detach().cpu().tolist())
                    forced_scores.extend(forced_logits[mask].float().detach().cpu().tolist())
                    forced_bce_sum+=float(torch.nn.functional.binary_cross_entropy_with_logits(forced_logits[mask].float(),y[mask],reduction='sum').detach())
                    forced_count+=int(mask.sum())
                    n=batch['out_mask'].shape[1];m=batch['pair_mask'].shape[2]
                    mass=(torch.softmax(logits.float().masked_fill(~legal,float('-inf')),1)[:,n*m:n*m+n]*(mask&(y==0))).sum(1)
                    valid=mask.any(1)
                    mass_sum+=float(mass[valid].sum().detach());labelled_states+=int(valid.sum())
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            B = int(batch["pos_mask"].shape[0])
            tot["loss"] += float(loss.detach()) * B
            tot["ce"] += parts["ce"] * B
            tot["rank"] += parts["rank"] * B
            tot["top1"] += top1_in_positive(logits, batch["pos_mask"], legal) * B
            tot["n_batches"] += 1
            tot["n_states"] += B
    ns = max(tot["n_states"], 1)
    return dict(loss=tot["loss"] / ns, ce=tot["ce"] / ns, rank=tot["rank"] / ns,
                top1=tot["top1"] / ns, n_batches=tot["n_batches"],
                n_states=tot["n_states"],forced_auc=binary_auc(forced_true,forced_scores),
                forced_bce=forced_bce_sum/max(1,forced_count),unforced_mass=mass_sum/max(1,labelled_states),
                forced_labels=forced_count)


_ID_RE = re.compile(r"_m(?P<m>\d+)_n\d+_(?P<band>loose|mid|tight)_(?P<rel>zero|perturbed)")


def stratified_indices(records, limit, seed=0):
    """Indices of a stratified subset of `records`: equal shares per
    (m, band, release) cell (parsed from instance_id; falls back to m alone),
    drawn with a fixed seed, so rollout-cost selection sees every regime at
    every epoch instead of whatever prefix the pickle happened to be written
    in. Returns all indices when limit is None or >= len(records)."""
    n = len(records)
    if limit is None or limit >= n:
        return list(range(n))
    cells = {}
    for i, rec in enumerate(records):
        hit = _ID_RE.search(str(rec.get("instance_id", "")))
        key = (int(rec["m"]), hit.group("band"), hit.group("rel")) if hit else (int(rec["m"]),)
        cells.setdefault(key, []).append(i)
    rng = random.Random(seed)
    for idxs in cells.values():
        rng.shuffle(idxs)
    keys = sorted(cells)
    chosen, k = [], 0
    while len(chosen) < limit and any(cells[key] for key in keys):
        key = keys[k % len(keys)]
        if cells[key]:
            chosen.append(cells[key].pop())
        k += 1
    return sorted(chosen)


def _rollout_metric(model, val_instances, expert_costs, device, batch_size):
    res = rollout(model, val_instances, device, batch_size=batch_size)
    costs = np.array([r["cost"] for r in res], dtype=float)
    out = dict(rollout_cost=float(costs.mean()),
               rollout_n_wait=float(np.mean([r["n_wait"] for r in res])),
               rollout_n_outsourced=float(np.mean([r["n_outsourced"] for r in res])),
               rollout_wall_s=float(sum(r["wall_s"] for r in res)))
    if expert_costs is not None:
        ex = np.array(expert_costs, dtype=float)
        out["rollout_gap_pct"] = float(np.mean((costs - ex) / np.maximum(ex, 1.0)) * 100)
    return out


def selection_indices(records, limit, seed, instance_ids=None):
    """Use an exact shared selection set when pools differ in size."""
    if instance_ids is None:
        return stratified_indices(records, limit, seed=seed)
    assert len(instance_ids) == len(set(instance_ids)), "duplicate selection IDs"
    lookup = {r["instance_id"]: i for i, r in enumerate(records)}
    assert len(lookup) == len(records), "duplicate validation IDs"
    assert set(instance_ids) <= set(lookup), "selection IDs absent from validation"
    assert instance_ids and (limit is None or len(instance_ids) == limit)
    return [lookup[k] for k in instance_ids]


def train(records_train, records_val, epochs, batch_size, lr, lam_rank, save_path,
          select_by="val_loss", val_instances=None, log_every=10, hidden=128,
          dropout=0.2, heads=8, allow_smoke=False, num_workers=None,
          prefetch_factor=4, compile_model=False, seed=42, device=None,
          weight_decay=1e-5, rollout_limit=None, rollout_batch_size=256,
          verbose=True, wait_weight=1.0, select_seed=None, selection_ids=None,
          forced_labels_train=None, forced_labels_val=None, forced_weight=0.0, semantic_weight=0.0,
          dagger_records=None, dagger_weight=1.0):
    """Appendix A `train(...)`. Returns dict(model, history, best, best_epoch,
    select_by, save_path, device); the checkpoint at `save_path` is the best
    epoch under `select_by`."""
    assert select_by in SELECT_BY, f"select_by must be one of {SELECT_BY}"
    assert epochs >= 1 and log_every >= 1
    tp = {r["pair_id"] for r in records_train}
    vp = {r["pair_id"] for r in records_val}
    assert tp.isdisjoint(vp), \
        f"train/val share pair_ids (leakage boundary of Sec.7): {sorted(tp & vp)[:5]}"
    ti = {r["instance_id"] for r in records_train}
    vi = {r["instance_id"] for r in records_val}
    assert ti.isdisjoint(vi), \
        f"train/val share instance_ids: {sorted(ti & vi)[:5]}"
    if dagger_records:
        assert all(r.get('source')=='dagger' and r['instance_id'] in ti and r['pair_id'] in tp for r in dagger_records), 'DAgger includes a non-training instance'
        assert not ({r['instance_id'] for r in dagger_records}&vi), 'DAgger validation leakage'
        records_train=list(records_train)+list(dagger_records)
    set_seed(seed)
    device = pick_device(device)
    train_ds = TrajectoryDataset(records_train, allow_smoke=allow_smoke,
                                 wait_weight=wait_weight,forced_labels=forced_labels_train,dagger_weight=dagger_weight)
    val_ds = TrajectoryDataset(records_val, allow_smoke=allow_smoke,forced_labels=forced_labels_val)
    assert train_ds.canonical == val_ds.canonical, (
        f"train/val records use different canonicals: {train_ds.canonical!r} vs "
        f"{val_ds.canonical!r}; a model must be selected on its own label variant")
    # Sec.3: the outsourcing rule changes which dispatch/outsource actions are
    # labelled positive at a given (q, U), so train/val must share the same
    # outsource_timing convention -- otherwise checkpoint selection compares
    # val loss under a different positive-set semantics than the model was
    # fit to, a silent train/val inconsistency of exactly the same kind the
    # pair_id/instance_id leakage checks above guard against.
    assert train_ds.outsource_timing == val_ds.outsource_timing, (
        f"train/val use different outsource_timing conventions (Sec.3): "
        f"{train_ds.outsource_timing!r} vs {val_ds.outsource_timing!r}")
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 4
    train_loader = _loader(train_ds, batch_size, True, seed, num_workers,
                           prefetch_factor, device)
    val_loader = _loader(val_ds, batch_size, False, seed, num_workers,
                         prefetch_factor, device)
    if select_by == "rollout_cost":
        if val_instances is None:
            # the selection subset is drawn with select_seed (default: the
            # training seed) so that seed-replication arms can share ONE subset
            keep = selection_indices(records_val, rollout_limit,
                                     seed=seed if select_seed is None else select_seed,
                                     instance_ids=selection_ids)
            val_instances = [record_instance(records_val[i]) for i in keep]
            expert_costs = [records_val[i]["expert_cost"] for i in keep]
        else:
            assert selection_ids is None, "explicit selection IDs require validation records"
            expert_costs = None
            if rollout_limit is not None:
                val_instances = val_instances[:rollout_limit]

    model = CostSetDispatchPolicy(hidden=hidden, dropout=dropout, heads=heads,
                                  forced_head=bool(forced_weight or semantic_weight)).to(device)
    raw_model = model
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if verbose:
        print(f"Device       : {device}")
        print(f"Train states : {len(train_ds)} ({len(records_train)} instances, "
              f"split={train_ds.split}) | Val states : {len(val_ds)} "
              f"({len(records_val)} instances, split={val_ds.split})")
        print(f"Buckets      : train {sorted(set(train_ds.shapes))}")
        print(f"Batch/loader : batch_size={batch_size} | workers={num_workers} | amp={use_amp}")
        print(f"Weights      : CE=1.0 | Rank(aux)={lam_rank} | wait_weight={wait_weight}")
        print(f"Select by    : {select_by} | outsource_timing={train_ds.outsource_timing} "
              f"| canonical={train_ds.canonical}")
        if select_by == "rollout_cost":
            print(f"Rollout sel. : {len(val_instances)} stratified val instances per logged epoch")

    history = []
    best, best_epoch = float("inf"), None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr = _epoch(model, train_loader, device, lam_rank, use_amp, opt, scaler,
                    use_weights=wait_weight != 1.0 or dagger_weight != 1.0,
                    forced_weight=forced_weight,semantic_weight=semantic_weight)
        sched.step()
        do_log = epoch == 1 or epoch % log_every == 0 or epoch == epochs
        # select_by="val_loss" evaluates val loss on EVERY epoch, so the best
        # epoch is chosen among all `epochs`, not just the logged ones (the
        # earlier code `continue`d past 90% of epochs when log_every=10,
        # silently restricting selection to epochs 1, 10, 20, ... epochs).
        # select_by="rollout_cost" still only rolls out on logged epochs (a
        # rollout is far more expensive than one val pass), matching Sec.10
        # / the docstring above and the self-test's log_every=2 checkpoints.
        if select_by != "val_loss" and not do_log:
            continue
        va = _epoch(model, val_loader, device, lam_rank, use_amp,
                    forced_weight=forced_weight,semantic_weight=semantic_weight)
        row = dict(epoch=epoch, minutes=(time.time() - t0) / 60,
                   train_loss=tr["loss"], train_ce=tr["ce"], train_rank=tr["rank"],
                   train_top1=tr["top1"], val_loss=va["loss"], val_top1=va["top1"])
        if forced_weight or semantic_weight:
            for metric in ['forced_auc','forced_bce','unforced_mass','forced_labels']:
                row['train_'+metric]=tr[metric];row['val_'+metric]=va[metric]
        if select_by == "rollout_cost" and do_log:
            row.update(_rollout_metric(raw_model, val_instances, expert_costs, device,
                                       rollout_batch_size))
        metric = row[select_by]
        if do_log:
            line = (f"Epoch {epoch:4d} | {row['minutes']:5.1f}m | "
                    f"Train {tr['loss']:.4f} [CE:{tr['ce']:.3f} Rank:{tr['rank']:.3f} "
                    f"top1:{tr['top1']:.3f}] | Val {va['loss']:.4f} (top1 {va['top1']:.3f})")
            if select_by == "rollout_cost":
                line += f" | Rollout cost {row['rollout_cost']:.2f}"
                if "rollout_gap_pct" in row:
                    line += f" (gap {row['rollout_gap_pct']:+.2f}%)"
                line += f" waits {row['rollout_n_wait']:.1f} {row['rollout_wall_s']:.1f}s"
            history.append(row)
            if verbose:
                print(line)
        if metric < best:
            best, best_epoch = metric, epoch
            save_checkpoint(raw_model, save_path, epoch=epoch, select_by=select_by,
                            metric=metric, lam_rank=lam_rank, lr=lr,
                            batch_size=batch_size, seed=seed,
                            outsource_timing=train_ds.outsource_timing,
                            canonical=train_ds.canonical, wait_weight=wait_weight,
                            select_seed=seed if select_seed is None else select_seed,
                            selection_ids=selection_ids,
                            features=cf.FEATURE_VERSION,forced_weight=forced_weight,semantic_weight=semantic_weight,
                            dagger_weight=dagger_weight,dagger_states=sum(len(r['states']) for r in (dagger_records or [])),
                            train_split=train_ds.split, val_split=val_ds.split)
            if verbose and do_log:
                print(f"   >>> New best {select_by}={best:.4f}; saved {save_path}")
    if verbose:
        print(f"Done. Best {select_by}={best:.4f} at epoch {best_epoch}")
    return dict(model=raw_model, history=history, best=best, best_epoch=best_epoch,
                select_by=select_by, save_path=save_path, device=str(device))


def config_from_env():
    env = os.environ.get
    return dict(
        train_pkl=env("COST_TRAIN_PKL", ""), val_pkl=env("COST_VAL_PKL", ""),
        save_path=env("COST_SAVE_PATH", "cost_setdispatch.pth"),
        epochs=int(env("COST_EPOCHS", 200)), batch_size=int(env("COST_BATCH_SIZE", 256)),
        lr=float(env("COST_LR", 1e-4)), lam_rank=float(env("COST_LAM_RANK", 0.2)),
        log_every=int(env("COST_LOG_EVERY", 10)), select_by=env("COST_SELECT_BY", "val_loss"),
        hidden=int(env("COST_HIDDEN", 128)), dropout=float(env("COST_DROPOUT", 0.2)),
        heads=int(env("COST_HEADS", 8)), seed=int(env("COST_SEED", 42)),
        num_workers=int(env("COST_NUM_WORKERS")) if env("COST_NUM_WORKERS") else None,
        prefetch_factor=int(env("COST_PREFETCH_FACTOR", 4)),
        compile_model=env("COST_COMPILE", "0") == "1",
        allow_smoke=env("COST_ALLOW_SMOKE", "0") == "1",
        rollout_limit=int(env("COST_ROLLOUT_LIMIT")) if env("COST_ROLLOUT_LIMIT") else None,
        rollout_batch_size=int(env("COST_ROLLOUT_BATCH", 256)),
        wait_weight=float(env("COST_WAIT_WEIGHT", 1.0)),
        select_seed=int(env("COST_SELECT_SEED")) if env("COST_SELECT_SEED") else None,
        selection_ids_path=env("COST_SELECT_IDS"),
        forced_train_pkl=env('COST_FORCED_TRAIN_PKL'),forced_val_pkl=env('COST_FORCED_VAL_PKL'),
        forced_weight=float(env('COST_FORCED_WEIGHT',0)),semantic_weight=float(env('COST_SEMANTIC_WEIGHT',0)),
        dagger_pkl=env('COST_DAGGER_PKL'),dagger_weight=float(env('COST_DAGGER_WEIGHT',1)),
        self_test=env("COST_SELF_TEST", "0") == "1",
    )


def self_test(save_path=None, device=None):
    """Synthetic end-to-end check (COST_SELF_TEST=1): heuristic-expert labels,
    a few epochs under both selection rules, decreasing training loss, a
    reloadable checkpoint with identical logits, and a completed rollout."""
    print("=== SELF-TEST train_cost_setdispatch ===")
    t0 = time.time()
    recs = synthetic_records(n_inst=48, shapes=((10, 2), (8, 3), (12, 4)), seed=11,
                             split="synthetic_train")
    val = synthetic_records(n_inst=16, shapes=((10, 2), (8, 3)), seed=12,
                            split="synthetic_val")
    save_path = save_path or os.path.join(
        tempfile.mkdtemp(prefix="cost_train_selftest_"), "selftest.pth")
    out = train(recs, val, epochs=6, batch_size=64, lr=2e-3, lam_rank=0.2,
                save_path=save_path, select_by="rollout_cost", log_every=2,
                hidden=32, dropout=0.1, heads=4, device=device, rollout_batch_size=16)
    hist = out["history"]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"], "training loss did not decrease"
    assert all("rollout_cost" in row for row in hist), "rollout metric missing"
    assert os.path.exists(save_path), "checkpoint not saved"
    dev = torch.device(out["device"])
    selected, ckpt = load_checkpoint(save_path, dev)
    assert ckpt["meta"]["select_by"] == "rollout_cost"
    assert ckpt["meta"]["epoch"] == out["best_epoch"]
    ds = TrajectoryDataset(val)
    one_bucket = [i for i, s in enumerate(ds.shapes) if s == ds.shapes[0]][:32]
    batch = cf.materialize_raw_features(_to_device(raw_collate([ds[i] for i in one_bucket]), dev))
    # the selected checkpoint is some epoch's weights; the identity check is
    # made on the final weights, saved and reloaded through the same path
    final_path = save_path + ".final"
    model = out["model"]
    model.eval()
    save_checkpoint(model, final_path, epoch=hist[-1]["epoch"])
    reloaded, _ = load_checkpoint(final_path, dev)
    with torch.no_grad():
        assert torch.equal(model(batch), reloaded(batch)), \
            "reloaded checkpoint disagrees with the trained model"
        assert torch.isfinite(selected(batch)).all()
    os.remove(final_path)
    out2 = train(recs, val, epochs=3, batch_size=64, lr=2e-3, lam_rank=0.2,
                 save_path=save_path, select_by="val_loss", log_every=1,
                 hidden=32, dropout=0.1, heads=4, device=device, verbose=False)
    assert out2["best_epoch"] is not None and os.path.exists(save_path)
    load_checkpoint(save_path, dev)
    print("history: " + "; ".join(
        f"ep{r['epoch']} train {r['train_loss']:.3f} val {r['val_loss']:.3f} "
        f"rollout {r['rollout_cost']:.1f} (gap {r['rollout_gap_pct']:+.1f}%)" for r in hist))
    print(f"=== SELF-TEST PASSED in {time.time() - t0:.1f}s (device {out['device']}) ===")
    return out


def main():
    cfg = config_from_env()
    if cfg["self_test"]:
        self_test(save_path=os.environ.get("COST_SAVE_PATH") or None)
        return None
    assert cfg["train_pkl"] and cfg["val_pkl"], \
        "set COST_TRAIN_PKL and COST_VAL_PKL (make_cost_labels pickles) or COST_SELF_TEST=1"
    records_train = load_records(cfg["train_pkl"])
    records_val = load_records(cfg["val_pkl"])
    import pickle
    def forced_table(path):
        if not path:return None
        with open(path,'rb') as f:return pickle.load(f)['labels']
    print("Run config:")
    for k in ("train_pkl", "val_pkl", "save_path", "epochs", "batch_size", "lr",
              "lam_rank", "log_every", "select_by", "hidden", "dropout", "heads",
              "seed", "allow_smoke", "rollout_limit", "wait_weight", "select_seed"):
        print(f"  {k.upper()}={cfg[k]}")
    return train(records_train, records_val, epochs=cfg["epochs"],
                 batch_size=cfg["batch_size"], lr=cfg["lr"], lam_rank=cfg["lam_rank"],
                 save_path=cfg["save_path"], select_by=cfg["select_by"],
                 log_every=cfg["log_every"], hidden=cfg["hidden"],
                 dropout=cfg["dropout"], heads=cfg["heads"],
                 allow_smoke=cfg["allow_smoke"], num_workers=cfg["num_workers"],
                 prefetch_factor=cfg["prefetch_factor"],
                 compile_model=cfg["compile_model"], seed=cfg["seed"],
                 rollout_limit=cfg["rollout_limit"],
                 rollout_batch_size=cfg["rollout_batch_size"],
                 wait_weight=cfg["wait_weight"], select_seed=cfg["select_seed"],
                 selection_ids=json.loads(Path(cfg["selection_ids_path"]).read_text())
                 if cfg["selection_ids_path"] else None,
                 forced_labels_train=forced_table(cfg['forced_train_pkl']),forced_labels_val=forced_table(cfg['forced_val_pkl']),
                 forced_weight=cfg['forced_weight'],semantic_weight=cfg['semantic_weight'],
                 dagger_records=load_records(cfg['dagger_pkl']) if cfg['dagger_pkl'] else None,dagger_weight=cfg['dagger_weight'])


if __name__ == "__main__":
    main()
