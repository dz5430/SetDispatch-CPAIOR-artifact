# -*- coding: utf-8 -*-
"""
Collector label CSVs -> per-grouping train/val record pickles for
`train_cost_setdispatch.py` (COST_SETDISPATCH_DESIGN.md v2 Sec. 7, step 4).

WHY THIS EXISTS. `make_cost_labels.py` builds ONE pickle for ONE split and
refuses (a) a frame whose rows map to more than one split and (b) any proven
row whose pair_id carries no split assignment. The initial training plan needs
many models -- 3 band models pooled over m=2..5, 4 machine-count models pooled
over bands, and 12 (band, m) cell models -- i.e. dozens of pickles that must
all be drawn from ONE pair_id partition. This module draws that partition once
over the whole pair_id universe and then calls `make_cost_labels.build_records`
per (grouping, split), so:

  * every model at every grouping validates on the SAME held-out job sets, so
    "band (m mixed)" vs "band x m (m separated)" is a controlled comparison of
    mixing machine counts and not a comparison of two validation sets;
  * no pair_id is on both sides of any model's split (Sec. 7's leakage
    boundary; `train()` asserts it independently);
  * a pilot (`--pairs N`) is NESTED inside the full run: the validation pairs
    are reserved from the whole universe FIRST, then the pilot takes a prefix
    of the global val list and a prefix of the global train list. So a pilot's
    val pairs are a subset of the full run's val pairs AND a pilot's train
    pairs never touch the full run's val pairs -- otherwise the pilot model,
    quoted later against the full run's validation split, would have been fit
    on most of it (found by test_prepare_cost_training_labels.py, which
    rejected the earlier "prefix of the shuffle, split within it" rule).

THE PAIR UNIVERSE IS READ FROM THE BUNDLE INDEX, NOT FROM WHAT IS COLLECTED.
`--index-csv` (default `<labels-dir>/../instance_index.csv`) fixes the shuffle
over all 1,250 pair_ids, so a run prepared while shards are still finishing
draws the same partition as a run prepared after they all land. Without it the
shuffle would depend on collection progress and two preparations would not be
comparable; that fallback is allowed but recorded as
`pair_universe_source="present"` in the report.

RUNNING THIS *IS* THE EXACT-REPLAY AUDIT OF THE REAL LABELS.
`build_records(..., verify=True)` (default) re-steps every stored state through
a fresh `PMSCostEnv`, checks the successor state, the action and every positive
against `cost_features.legal_masks`, and `record_from_solution` asserts the
stored cost equals the cost of the stored assignment and that the raw start
times replay exactly. On a column or convention mismatch this script fails
loudly instead of writing records. `--no-verify` is for re-runs only.

Unproven rows are never labelled (`make_cost_labels.is_proven`), are counted in
the report, and an empty shard CSV (task not finished) is recorded with 0 rows
rather than silently dropped -- so the report doubles as the coverage table.

CLI (run with cwd = the project folder):

    python prepare_cost_training_labels.py \
        --labels-dir /home/dz5430/typeA_training_60_20260916/Cluster/labels \
        --out-dir outputs/cost_policy_train/pilot250 \
        --groupings band band_machine --pairs 250

    python prepare_cost_training_labels.py \
        --labels-dir .../Cluster/labels --out-dir outputs/cost_policy_train/full \
        --groupings band machine band_machine
"""

import argparse
import datetime as _dt
import glob
import json
import os
import random
from collections import Counter

import pandas as pd

import make_cost_labels as mcl
from pms_cost_env import DECODER_VERSION, LABEL_CANONICALS, OUTSOURCE_TIMINGS

GROUPINGS = ("pooled", "band", "machine", "band_machine")
BAND_ORDER = {"loose": 0, "mid": 1, "tight": 2}
REQUIRED = ("instance_id", "pair_id", "m", "pressure_band",
            "machine_alloc_pms", "start_times", "total_cost_pms")


def read_label_frames(labels_dir):
    """Every `*_optimal.csv` of the collector's labels/ dir -> (frame, shards).

    Empty shard CSVs are expected while the array is still running (the
    collector writes a header-only file for a shard with no proven result yet)
    and are reported with rows=0, never dropped silently."""
    paths = sorted(glob.glob(os.path.join(labels_dir, "*_optimal.csv")))
    assert paths, f"no *_optimal.csv in {labels_dir!r} -- run collect_typeA_training.py first"
    frames, shards = [], []
    for path in paths:
        frame = pd.read_csv(path)
        shards.append(dict(file=os.path.basename(path), rows=int(len(frame))))
        if len(frame):
            frames.append(frame)
    assert frames, f"all {len(paths)} label CSVs in {labels_dir!r} are empty"
    df = pd.concat(frames, ignore_index=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, f"label CSVs lack required columns {missing}"
    assert "proven_optimal" in df.columns or "label_status" in df.columns, \
        "label CSVs carry neither proven_optimal nor label_status: cannot tell " \
        "a proven optimum from an incumbent (make_cost_labels.is_proven)"
    dup = df["instance_id"].duplicated()
    assert not dup.any(), \
        f"duplicate instance_id across shards: {df.loc[dup, 'instance_id'].tolist()[:5]}"
    return df, shards


def pair_universe(labels_dir, index_csv, present):
    """The pair_id universe the shuffle is drawn over, and where it came from."""
    if index_csv is None:
        index_csv = os.path.join(os.path.dirname(os.path.abspath(labels_dir)),
                                 "instance_index.csv")
    if os.path.exists(index_csv):
        ids = pd.read_csv(index_csv, usecols=["pair_id"])["pair_id"].astype(str)
        universe = sorted(set(ids))
        unknown = sorted(set(present) - set(universe))
        assert not unknown, \
            f"label rows carry pair_ids absent from {index_csv}: {unknown[:5]}"
        return universe, "index", index_csv
    return sorted(set(present)), "present", None


def pair_partition(universe, val_frac, seed, n_pairs=None):
    """One shuffle of the whole universe -> (train, val, selected).

    The validation pairs are reserved from the WHOLE universe first; a pilot
    then draws a prefix of each side. This makes every pilot nested in the
    full run: pilot val is a subset of the full val set, and pilot train is a
    subset of the full train set, so a pilot checkpoint can be quoted against
    the full validation split without having been fitted on part of it.
    Splitting within a prefix of the shuffle (the earlier rule) satisfied the
    first property and violated the second."""
    order = list(universe)
    random.Random(seed).shuffle(order)
    assert len(order) >= 2, "need at least 2 pair_ids"
    n_val = max(1, int(round(val_frac * len(order))))
    assert n_val < len(order), "val_frac leaves no training pairs"
    val_all, train_all = order[:n_val], order[n_val:]
    if n_pairs is None:
        val, train = val_all, train_all
    else:
        n_pairs = int(n_pairs)
        assert 2 <= n_pairs <= len(order), \
            f"--pairs {n_pairs} outside [2, {len(order)}]"
        k_val = max(1, int(round(val_frac * n_pairs)))
        k_train = n_pairs - k_val
        assert k_train >= 1, f"--pairs {n_pairs} leaves no training pairs"
        assert k_val <= len(val_all) and k_train <= len(train_all), \
            f"--pairs {n_pairs} needs {k_val} val / {k_train} train pairs but the "\
            f"universe reserves {len(val_all)} / {len(train_all)}"
        val, train = val_all[:k_val], train_all[:k_train]
    return sorted(train), sorted(val), sorted(train + val)


def group_labels(df, grouping):
    """Group key per row. `pooled` is one model; `band` pools m=2..5 within a
    pressure band; `machine` pools the three bands within one m (the grouping
    that matches the IJOC cycle's one-model-per-machine-count convention);
    `band_machine` separates both."""
    assert grouping in GROUPINGS, f"unknown grouping {grouping!r}"
    band = df["pressure_band"].astype(str)
    mach = df["m"].astype(int).astype(str)
    if grouping == "pooled":
        return pd.Series("pooled", index=df.index)
    if grouping == "band":
        return "band_" + band
    if grouping == "machine":
        return "m" + mach
    return "band_" + band + "_m" + mach


def summarize(records):
    kinds, pos_multi, by_m = Counter(), Counter(), {}
    for rec in records:
        slot = by_m.setdefault(int(rec["m"]), dict(records=0, states=0))
        slot["records"] += 1
        slot["states"] += len(rec["states"])
        for st in rec["states"]:
            kinds[st["action"][0]] += 1
            if len(st["positives"]) > 1:
                pos_multi[st["action"][0]] += 1
    n_states = sum(kinds.values())
    return dict(
        n_records=len(records), n_states=n_states,
        action_kinds=dict(kinds), n_multi_positive=dict(pos_multi),
        wait_share_pct=round(100.0 * kinds["wait"] / max(1, n_states), 2),
        by_m={m: dict(v, state_share_pct=round(100.0 * v["states"] / max(1, n_states), 2))
              for m, v in sorted(by_m.items())},
        mean_expert_cost=round(sum(r["expert_cost"] for r in records) / max(1, len(records)), 1),
    )


def prepare(labels_dir, out_dir, groupings=("band", "band_machine"), val_frac=0.2,
            seed=42, n_pairs=None, outsource_timing="latest", verify=True,
            index_csv=None, epochs=60, hidden=128, batch_size=256, lr=1e-4,
            select_by="val_loss", verbose=True, canonical="raw", wait_weight=1.0,
            rollout_limit=None, split_assignment_csv=None):
    """`canonical` (raw | semi_active | plan_safe) is the label variant every
    record of this preparation is built with; `wait_weight` and
    `rollout_limit` are written into train_tasks.csv for the trainer (the
    tasks table is the single place a training arm is specified)."""
    assert outsource_timing in OUTSOURCE_TIMINGS, f"unknown rule {outsource_timing!r}"
    assert canonical in LABEL_CANONICALS, \
        f"canonical {canonical!r} is not a label variant; choose from {LABEL_CANONICALS}"
    groupings = tuple(dict.fromkeys(groupings))
    os.makedirs(out_dir, exist_ok=True)
    df, shards = read_label_frames(labels_dir)
    present = df["pair_id"].astype(str)
    universe, source, index_path = pair_universe(labels_dir, index_csv, present)
    if split_assignment_csv is None:
        train_pairs, val_pairs, selected = pair_partition(universe, val_frac, seed, n_pairs)
    else:
        assert n_pairs is None, 'explicit partition must use the full dataset'
        partition = pd.read_csv(split_assignment_csv, dtype={'pair_id': str})
        assert partition.pair_id.is_unique and set(partition.split) == {'train', 'val'}
        assert set(partition.pair_id) == set(universe), 'partition does not cover exactly the dataset'
        train_pairs = set(partition.loc[partition.split == 'train', 'pair_id'])
        val_pairs = set(partition.loc[partition.split == 'val', 'pair_id'])
        selected = train_pairs | val_pairs
    split_of = {p: "train" for p in train_pairs}
    split_of.update({p: "val" for p in val_pairs})

    keep = present.isin(split_of)
    if verbose:
        print(f"label rows: {len(df)} across {len(shards)} shards "
              f"({sum(s['rows'] == 0 for s in shards)} empty); pair universe "
              f"{len(universe)} from {source}; selected {len(selected)} pairs "
              f"-> {len(train_pairs)} train / {len(val_pairs)} val; "
              f"rows in selected pairs: {int(keep.sum())}", flush=True)
    df = df.loc[keep].copy()
    assert len(df), "no label rows fall in the selected pair_ids"
    pairs_col = df["pair_id"].astype(str)

    pd.DataFrame(dict(pair_id=sorted(split_of), split=[split_of[p] for p in sorted(split_of)])
                 ).to_csv(os.path.join(out_dir, "split_assignment.csv"), index=False)

    report = dict(
        created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        labels_dir=os.path.abspath(labels_dir), out_dir=os.path.abspath(out_dir),
        decoder_version=DECODER_VERSION, canonical=canonical,
        wait_weight=wait_weight, rollout_limit=rollout_limit,
        outsource_timing=outsource_timing, verify=bool(verify), seed=seed,
        val_frac=val_frac, n_pairs_requested=n_pairs,
        pair_universe=len(universe), pair_universe_source=source,
        pair_index_csv=index_path, n_pairs_selected=len(selected),
        n_train_pairs=len(train_pairs), n_val_pairs=len(val_pairs),
        shards=shards, label_rows_total=int(keep.shape[0]),
        label_rows_selected=int(len(df)), groupings={}, tasks=[])

    for grouping in groupings:
        keys = group_labels(df, grouping)
        report["groupings"][grouping] = {}
        for key in sorted(set(keys), key=lambda k: (len(k), k)):
            entry = {}
            for split in ("train", "val"):
                rows = df.loc[(keys == key) & (pairs_col.map(split_of) == split)]
                if not len(rows):
                    entry[split] = dict(n_records=0, n_states=0, pkl=None)
                    continue
                split_name = f"{split}_{key}"
                records = mcl.build_records(
                    rows, {p: split_name for p in rows["pair_id"].astype(str)},
                    canonical=canonical, outsource_timing=outsource_timing,
                    verify=verify, verbose=False)
                assert records, f"{key}/{split}: every row was unproven"
                pkl = os.path.join(out_dir, f"{key}_{split}.pkl")
                header = mcl.save_records(records, pkl)
                stats = summarize(records)
                stats.update(pkl=os.path.basename(pkl), split_name=split_name,
                             n_rows=int(len(rows)),
                             n_unproven=int(len(rows)) - len(records),
                             pkl_bytes=os.path.getsize(pkl),
                             header={k: v for k, v in header.items() if k != "created_utc"})
                entry[split] = stats
                if verbose:
                    print(f"  {grouping:13s} {key:22s} {split:5s}: "
                          f"{stats['n_records']:6d} rec / {stats['n_states']:8d} states "
                          f"({stats['wait_share_pct']:.1f}% wait, "
                          f"{stats['n_unproven']} unproven skipped) -> {stats['pkl']}",
                          flush=True)
                del records
            report["groupings"][grouping][key] = entry
            if entry["train"]["n_states"] and entry["val"]["n_states"]:
                report["tasks"].append(dict(
                    task_id=len(report["tasks"]), grouping=grouping, group=key,
                    train_pkl=entry["train"]["pkl"], val_pkl=entry["val"]["pkl"],
                    save_path=f"{key}.pth", epochs=epochs, hidden=hidden,
                    batch_size=batch_size, lr=lr, lam_rank=0.2,
                    select_by=select_by, outsource_timing=outsource_timing,
                    canonical=canonical, wait_weight=wait_weight, seed=seed,
                    rollout_limit="" if rollout_limit is None else int(rollout_limit),
                    train_states=entry["train"]["n_states"],
                    val_states=entry["val"]["n_states"]))

    tasks = pd.DataFrame(report["tasks"])
    tasks.to_csv(os.path.join(out_dir, "train_tasks.csv"), index=False)
    with open(os.path.join(out_dir, "prepare_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    if verbose:
        print(f"\n{len(tasks)} training tasks -> {os.path.join(out_dir, 'train_tasks.csv')}"
              f"  (slurm --array=0-{max(len(tasks) - 1, 0)})")
        print(f"report -> {os.path.join(out_dir, 'prepare_report.json')}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels-dir", required=True, help="the collector's labels/ directory")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--groupings", nargs="+", default=["band", "band_machine"],
                    choices=GROUPINGS)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pairs", type=int, default=None,
                    help="pilot: use only the first N pair_ids of the shuffle")
    ap.add_argument("--outsource-timing", default="latest", choices=OUTSOURCE_TIMINGS)
    ap.add_argument("--index-csv", default=None,
                    help="bundle instance_index.csv fixing the pair_id universe")
    ap.add_argument("--no-verify", dest="verify", action="store_false", default=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--select-by", default="val_loss", choices=("val_loss", "rollout_cost"))
    ap.add_argument("--canonical", default="raw", choices=LABEL_CANONICALS,
                    help="label variant: raw (pilot), semi_active, plan_safe")
    ap.add_argument("--wait-weight", type=float, default=1.0,
                    help="training loss weight of WAIT states (control arm)")
    ap.add_argument("--rollout-limit", type=int, default=None,
                    help="stratified val subset size for rollout-cost selection")
    a = ap.parse_args(argv)
    prepare(a.labels_dir, a.out_dir, groupings=a.groupings, val_frac=a.val_frac,
            seed=a.seed, n_pairs=a.pairs, outsource_timing=a.outsource_timing,
            verify=a.verify, index_csv=a.index_csv, epochs=a.epochs, hidden=a.hidden,
            batch_size=a.batch_size, lr=a.lr, select_by=a.select_by,
            canonical=a.canonical, wait_weight=a.wait_weight, rollout_limit=a.rollout_limit)


if __name__ == "__main__":
    main()
