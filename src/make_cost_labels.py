# -*- coding: utf-8 -*-
"""
Label CSVs -> exact-replay trajectory records for the cost-trained
SetDispatch policy (COST_SETDISPATCH_DESIGN.md v2, Sec. 7 and Appendix A).

INPUT. The collector's label CSVs (collect_typeA_training.py: one instance
row per line with `machine_alloc_pms`, `start_times`, `total_cost_pms`,
`proven_optimal` / `label_status`, `pair_id`, `instance_id`, `I`, and the
instance columns `rho, eps, out_cost, tau_m1..tau_mK, cost_m1..cost_mK` as
python-list strings) and the Stage-1 pilot CSV with the names `opt_alloc`,
`opt_starts`, `opt_cost`, `n`. Column aliases are resolved per row, so both
layouts pass through the same code.

WHAT IS STORED (Sec. 7), per instance: instance_id, pair_id, split, n, m, the
integer arrays r, d, tau, cost, e, the feature `scales`, the expert alloc /
starts / expert_cost, canonical, outsource_timing, decoder_version, and per
visited state (q, unsched, action, positives). t, E, j*, the legal masks and
every feature are recomputed from (q, unsched) at dataset time, so a feature
change never requires re-labelling; a DECODER change does, which is why the
decoder_version is stored and checked by the dataset.

WHY EXACT REPLAY. The states are produced by pms_cost_env.extract_trajectory:
the expert's raw assignment, outsourced set, machine sequences and start
times driven through the env's own legal actions (unit waits reproduce every
integer start; ~91 % of the local time-indexed optima carry solver-arbitrary
idle that an event-only wait could not reach, Sec. 0). extract_trajectory
already asserts alloc / starts / cost equality; `verify=True` additionally
re-steps every stored state through a fresh PMSCostEnv (verify_trajectory:
successor state, action legal, positives legal, final alloc / starts /
cost) and asserts flat_mask[index(a)] == 1 for every positive under
cost_features.legal_masks -- the numpy twin of the GPU mask the trainer
uses. Every record also carries the replay report (n_wait, ...).

RULES THE BUILDER ENFORCES
  * never labels an unproven row: a row is proven iff `proven_optimal` is
    true or `label_status == "optimal"`; a frame with neither column is
    refused outright rather than silently skipped;
  * the split is an explicit assignment keyed by pair_id (step 4 splits
    BEFORE extraction so the two release variants and every (m, band)
    variant of a pair stay together); a pair_id without an assignment is an
    error, not a default;
  * one output holds one split, one canonical and one outsource_timing
    (`save_records` asserts it), so a pickle cannot mix train and val or raw
    and left-shifted trajectories;
  * the canonical (raw | semi_active | plan_safe, pms_cost_env.LABEL_CANONICALS)
    is recorded in every record and asserted uniform per output. All three
    are admissible labels since 20 Sept 2026 (the first pilot trained on raw
    and over-waited; see pms_cost_env's module docstring). A canonical that
    is in CANONICALS but not in LABEL_CANONICALS is a diagnostic and may only
    be written into a split whose name starts with "diagnostic";
  * `records_from_local_optima` labels the 1,199 local n=60 EVALUATION optima
    with split="evaluation_smoke"; TrajectoryDataset refuses that split
    unless allow_smoke=True, so they can be used for the smoke run of
    Sec. 10 and never slip into training.

CLI:  python make_cost_labels.py --labels a.csv b.csv --split-csv splits.csv
          --out train.pkl [--canonical raw] [--outsource-timing latest|early|late]
          [--verify | --no-verify] [--limit N]
"""

import argparse
import ast
import datetime as _dt
import pickle
import re

import numpy as np
import pandas as pd

import cost_features as cf
from cost_setdispatch_policy import (SMOKE_SPLIT, action_to_index,
                                     flat_mask_numpy)
from pms_cost_env import (CANONICALS, DECODER_VERSION, LABEL_CANONICALS,
                          OUTSOURCE_TIMINGS, PMSCostEnv, expert_cost,
                          extract_trajectory, verify_trajectory)

ALLOC_COLS = ("machine_alloc_pms", "opt_alloc")
START_COLS = ("start_times", "opt_starts")
COST_COLS = ("total_cost_pms", "opt_cost")
N_COLS = ("I", "n")
DIAGNOSTIC_PREFIX = "diagnostic"


def _lit(v):
    return list(ast.literal_eval(v)) if isinstance(v, str) else list(v)


def _is_null(v):
    return isinstance(v, float) and np.isnan(v)


def _first(row, names):
    for nm in names:
        if nm in row and not _is_null(row[nm]):
            return row[nm]
    raise KeyError(f"row lacks any of {names}")


def _row_m(row):
    """m of ONE row = its non-null tau_m<j> columns, contiguous 1..m, each
    with a non-null cost_m<j>. The collector writes one shard per (m, n,
    band) and the CLI concatenates shards, so an m=2 row inside a frame that
    also holds m=3 rows carries a NaN tau_m3 column; counting columns instead
    of values would read that row as m=3 and fail on the NaN."""
    js = sorted(int(mt.group(1)) for c in row.index
                for mt in [re.fullmatch(r"tau_m(\d+)", str(c))]
                if mt and not _is_null(row[c]))
    assert js, "row has no non-null tau_m<j> columns"
    assert js == list(range(1, len(js) + 1)), f"tau_m columns not contiguous: {js}"
    missing = [j for j in js if f"cost_m{j}" not in row or _is_null(row[f"cost_m{j}"])]
    assert not missing, f"row has tau_m but no cost_m for machines {missing}"
    return len(js)


def is_proven(row):
    """True iff the row carries a proof of optimality. Raises when the frame
    has no provenance column at all.

    `proven_optimal` is parsed by the value's own truthiness, not by matching
    a fixed blacklist of false-spellings: a real collector CSV can force this
    column to object dtype (some other row in the same file has a blank/NaN
    cell), so "0.0", "0.00", "-0.0", "no", "n", ... all arrive as non-empty
    Python strings whose bool() is True even though they mean False. A
    string blacklist that stops at "false"/"0"/"nan"/"" silently treats every
    other false-spelling as proven, which is exactly the hard rule this
    module's docstring forbids ("never labels an unproven row"). Parsing the
    value as a float first (so "0", "0.0", "1", "1.0" all resolve correctly)
    and falling back to an explicit true-word allow-list (so an unrecognized
    string fails closed, not open) closes that gap."""
    if "proven_optimal" in row:
        v = row["proven_optimal"]
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        s = str(v).strip().lower()
        if s in ("nan", ""):
            return False          # missing value, not a proof
        try:
            f = float(s)
            return not np.isnan(f) and bool(f)   # float("nan") is truthy; guard it
        except ValueError:
            return s in ("true", "t", "yes", "y", "1")
    if "label_status" in row:
        return str(row["label_status"]).strip().lower() == "optimal"
    raise KeyError("row has neither proven_optimal nor label_status: cannot "
                   "tell a proven optimum from an incumbent")


def row_to_solution(row):
    """One label row -> dict(instance_id, pair_id, n, m, inst, alloc, starts,
    expert_cost, proven). Padded Stage-1 vectors are truncated to n."""
    m = _row_m(row)
    rho = [int(v) for v in _lit(row["rho"])]
    n = int(_first(row, N_COLS)) if any(c in row for c in N_COLS) else len(rho)
    cut = lambda col: [int(v) for v in _lit(row[col])[:n]]
    rho = rho[:n]
    eps, out_cost = cut("eps"), cut("out_cost")
    tau = [list(x) for x in zip(*[cut(f"tau_m{j+1}") for j in range(m)])]
    cost = [list(x) for x in zip(*[cut(f"cost_m{j+1}") for j in range(m)])]
    assert len(rho) == len(eps) == len(out_cost) == len(tau) == len(cost) == n, \
        "ragged instance vectors"
    alloc = [int(a) for a in _lit(_first(row, ALLOC_COLS))[:n]]
    starts = [int(s) for s in _lit(_first(row, START_COLS))[:n]]
    total = float(_first(row, COST_COLS))
    assert abs(total - round(total)) < 1e-6, f"non-integer stored cost {total}"
    instance_id = str(row["instance_id"]) if "instance_id" in row else None
    pair_id = str(row["pair_id"]) if "pair_id" in row else None
    return dict(instance_id=instance_id, pair_id=pair_id, n=n, m=m,
                inst=dict(rho=rho, eps=eps, tau=tau, cost=cost, out_cost=out_cost),
                alloc=alloc, starts=starts, expert_cost=int(round(total)),
                proven=is_proven(row))


def record_from_solution(inst, alloc, starts, cost, instance_id, pair_id, split,
                         canonical="raw", outsource_timing="latest", verify=True):
    """Exact replay of one expert solution -> one trajectory record."""
    assert canonical in CANONICALS, f"unknown canonical {canonical!r}"
    assert outsource_timing in OUTSOURCE_TIMINGS, \
        f"unknown outsource_timing {outsource_timing!r}"
    if canonical not in LABEL_CANONICALS:
        assert str(split).startswith(DIAGNOSTIC_PREFIX), (
            f"canonical={canonical!r} is not a label variant; it may only be "
            f"written into a '{DIAGNOSTIC_PREFIX}*' split, not {split!r}")
    env = PMSCostEnv(**inst)
    alloc = [int(a) for a in alloc]
    starts = [int(s) for s in starts]
    cost = int(cost)
    assert expert_cost(alloc, env.cost, env.out_cost) == cost, (
        f"{instance_id}: stored cost {cost} != cost of the stored assignment "
        f"{expert_cost(alloc, env.cost, env.out_cost)}")
    states, report = extract_trajectory(env, alloc, starts, canonical=canonical,
                                        outsource_timing=outsource_timing)
    assert report["cost"] == cost and report["assignment_exact"]
    assert report["starts_exact"] or canonical == "plan_safe", \
        f"{instance_id}: start times not reproduced under canonical={canonical!r}"
    r = np.asarray(inst["rho"], dtype=np.int64)
    d = np.asarray(inst["eps"], dtype=np.int64)
    tau = np.asarray(inst["tau"], dtype=np.int64)
    cmat = np.asarray(inst["cost"], dtype=np.int64)
    e = np.asarray(inst["out_cost"], dtype=np.int64)
    n, m = tau.shape
    if verify:
        target = starts if canonical == "raw" else env.starts
        verify_trajectory(dict(r=r, d=d, tau=tau, cost=cmat, e=e), states,
                          alloc, target, cost)
        for i, st in enumerate(states):
            pair, out, wait = cf.legal_masks(r, d, tau, st["q"], st["unsched"])
            flat = flat_mask_numpy(pair, out, wait)
            assert flat[action_to_index(st["action"], n, m)], \
                f"{instance_id} state {i}: action illegal under cost_features.legal_masks"
            assert all(flat[action_to_index(p, n, m)] for p in st["positives"]), \
                f"{instance_id} state {i}: a positive is illegal under cost_features.legal_masks"
    return dict(
        instance_id=instance_id, pair_id=pair_id, split=split, n=int(n), m=int(m),
        r=r, d=d, tau=tau, cost=cmat, e=e, scales=cf.scales(r, d, tau, e),
        alloc=alloc, starts=starts, expert_cost=cost,
        canonical=canonical, outsource_timing=outsource_timing,
        decoder_version=DECODER_VERSION,
        states=[dict(q=tuple(int(v) for v in st["q"]),
                     unsched=tuple(int(k) for k in st["unsched"]),
                     action=tuple(st["action"]),
                     positives=tuple(tuple(p) for p in st["positives"]))
                for st in states],
        replay={k: v for k, v in report.items() if k != "trace"},
    )


def _frames(rows):
    """rows: DataFrame | path | list of either -> one DataFrame."""
    if isinstance(rows, (list, tuple)):
        parts = [_frames(x) for x in rows]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if isinstance(rows, pd.DataFrame):
        return rows
    return pd.read_csv(rows)


def _split_map(split_of_pair_id):
    """dict | DataFrame(pair_id, split) | csv path -> dict."""
    if isinstance(split_of_pair_id, dict):
        return {str(k): str(v) for k, v in split_of_pair_id.items()}
    df = split_of_pair_id if isinstance(split_of_pair_id, pd.DataFrame) \
        else pd.read_csv(split_of_pair_id)
    assert {"pair_id", "split"} <= set(df.columns), "split table needs pair_id, split"
    dup = df["pair_id"].duplicated()
    assert not dup.any(), f"pair_id assigned twice: {df.loc[dup, 'pair_id'].tolist()[:5]}"
    return {str(p): str(s) for p, s in zip(df["pair_id"], df["split"])}


def build_records(rows, split_of_pair_id, canonical="raw", outsource_timing="latest",
                  verify=True, limit=None, verbose=True):
    """Label rows -> records of one split. Refuses unproven rows (skipped and
    counted), unassigned pair_ids, and a mix of splits within the call."""
    df = _frames(rows)
    if limit is not None:
        df = df.head(int(limit))
    assert len(df) > 0, "no label rows"
    split_map = _split_map(split_of_pair_id)
    records, n_unproven = [], 0
    for i, (_, row) in enumerate(df.iterrows()):
        sol = row_to_solution(row)
        if not sol["proven"]:
            n_unproven += 1
            continue
        pair_id = sol["pair_id"] if sol["pair_id"] is not None else sol["instance_id"]
        assert pair_id is not None, f"row {i} has neither pair_id nor instance_id"
        instance_id = sol["instance_id"] if sol["instance_id"] is not None \
            else f"{pair_id}_row{i}"
        assert pair_id in split_map, f"pair_id {pair_id!r} (row {i}) has no split assignment"
        split = split_map[pair_id]
        if records and split != records[0]["split"]:
            raise ValueError(
                f"rows mix splits {records[0]['split']!r} and {split!r}; build one "
                "output per split")
        records.append(record_from_solution(
            sol["inst"], sol["alloc"], sol["starts"], sol["expert_cost"],
            instance_id=instance_id, pair_id=pair_id, split=split,
            canonical=canonical, outsource_timing=outsource_timing, verify=verify))
    if verbose:
        n_states = sum(len(r["states"]) for r in records)
        n_wait = sum(r["replay"]["n_wait"] for r in records)
        print(f"build_records: {len(records)} proven rows -> {n_states} states "
              f"({n_wait} unit waits), {n_unproven} unproven rows skipped, "
              f"canonical={canonical} outsource_timing={outsource_timing} "
              f"verify={verify}")
    return records


def check_uniform(records):
    """One split, canonical, outsource_timing and decoder version per output."""
    assert len(records) > 0, "no records"
    for key in ("split", "canonical", "outsource_timing", "decoder_version"):
        vals = {rec[key] for rec in records}
        assert len(vals) == 1, f"records mix {key}: {sorted(map(str, vals))}"
    ids = [rec["instance_id"] for rec in records]
    assert len(set(ids)) == len(ids), "duplicate instance_id among records"
    return dict(split=records[0]["split"], canonical=records[0]["canonical"],
                outsource_timing=records[0]["outsource_timing"],
                decoder_version=records[0]["decoder_version"])


def save_records(records, path):
    header = check_uniform(records)
    header.update(n_records=len(records),
                  n_states=sum(len(r["states"]) for r in records),
                  created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat())
    with open(path, "wb") as fh:
        pickle.dump(dict(header=header, records=records), fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    return header


def load_records(path, require_current_decoder=True):
    with open(path, "rb") as fh:
        blob = pickle.load(fh)
    assert isinstance(blob, dict) and "records" in blob and "header" in blob, \
        f"{path} is not a make_cost_labels pickle"
    header = check_uniform(blob["records"])
    assert header["split"] == blob["header"]["split"], "header/records disagree"
    if require_current_decoder:
        assert header["decoder_version"] == DECODER_VERSION, (
            f"{path}: labels from decoder {header['decoder_version']!r}, "
            f"current is {DECODER_VERSION!r}; rebuild")
    return blob["records"]


_STOCK_PAIR = re.compile(r"^A2_m\d+_n(\d+)_\w+?_(?:zero|perturbed)_r(\d+)$")


def _pair_id_of_local(instance_id):
    """The n=60 stock's pair_id convention (instances_typeA/*.csv):
    A2_m2_n60_loose_zero_r000 -> evaluation_n60_rep000."""
    mt = _STOCK_PAIR.match(instance_id)
    return f"evaluation_n{mt.group(1)}_rep{mt.group(2)}" if mt else instance_id


def records_from_local_optima(limit=None, canonical="raw", outsource_timing="latest",
                              verify=True):
    """SMOKE ONLY: records from local_optima.load_local_optima_60 (proven n=60
    EVALUATION optima) with split='evaluation_smoke'."""
    from local_optima import load_local_optima_60
    out = []
    for rec in load_local_optima_60(limit=limit):
        assert rec["proven"], "load_local_optima_60 returned an unproven row"
        out.append(record_from_solution(
            rec["inst"], rec["alloc"], rec["starts"], rec["cost"],
            instance_id=rec["instance_id"],
            pair_id=_pair_id_of_local(rec["instance_id"]), split=SMOKE_SPLIT,
            canonical=canonical, outsource_timing=outsource_timing, verify=verify))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", nargs="+", required=True, help="label CSV file(s)")
    ap.add_argument("--split-csv", required=True, help="CSV with columns pair_id, split")
    ap.add_argument("--out", required=True, help="output pickle")
    ap.add_argument("--canonical", default="raw", choices=CANONICALS)
    ap.add_argument("--outsource-timing", default="latest", choices=OUTSOURCE_TIMINGS)
    ap.add_argument("--verify", dest="verify", action="store_true", default=True,
                    help="re-step every state through PMSCostEnv (default on)")
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only")
    args = ap.parse_args(argv)
    records = build_records(args.labels, args.split_csv, canonical=args.canonical,
                            outsource_timing=args.outsource_timing,
                            verify=args.verify, limit=args.limit)
    header = save_records(records, args.out)
    print(f"saved {header['n_records']} records / {header['n_states']} states "
          f"(split={header['split']}) -> {args.out}")


if __name__ == "__main__":
    main()
