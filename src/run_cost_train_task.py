# -*- coding: utf-8 -*-
"""
One row of `train_tasks.csv` -> one trained checkpoint + one summary JSON.

The Slurm array task id selects the row (grouping, group, train/val pickle,
hyper-parameters) that `prepare_cost_training_labels.py` wrote, sets the COST_*
environment the trainer reads (`train_cost_setdispatch.config_from_env`), and
runs it. Values already present in the environment WIN over the table, so the
submit script can override a hyper-parameter for a whole array without
rewriting the table (`os.environ.setdefault`); the summary records what was
actually used, not what the table proposed.

GPU PREFLIGHT. The trainer runs happily on CPU and would then silently burn a
multi-day GPU allocation at a fraction of the throughput, so this refuses to
start when CUDA is unavailable unless COST_ALLOW_CPU=1 is set deliberately.

Usage (from the directory holding the training modules):

    python -u run_cost_train_task.py --tasks-csv <prep-dir>/train_tasks.csv \
        --task-id "${SLURM_ARRAY_TASK_ID}" --out-dir checkpoints
"""

import argparse
import json
import os
import socket
import time

import pandas as pd

COST_KEYS = ("COST_TRAIN_PKL", "COST_VAL_PKL", "COST_SAVE_PATH", "COST_EPOCHS",
             "COST_BATCH_SIZE", "COST_LR", "COST_LAM_RANK", "COST_SELECT_BY",
             "COST_HIDDEN", "COST_DROPOUT", "COST_HEADS", "COST_SEED",
             "COST_LOG_EVERY", "COST_NUM_WORKERS", "COST_ROLLOUT_LIMIT",
             "COST_ROLLOUT_BATCH", "COST_ALLOW_SMOKE", "COST_WAIT_WEIGHT", "COST_SELECT_SEED",
             "COST_SELECT_IDS", "COST_FEATURES", "COST_FORCED_WEIGHT", "COST_SEMANTIC_WEIGHT",
             "COST_FORCED_TRAIN_PKL", "COST_FORCED_VAL_PKL", "COST_DAGGER_PKL", "COST_DAGGER_WEIGHT",
             "COST_SLACK_CACHE")


def load_task(tasks_csv, task_id):
    tasks = pd.read_csv(tasks_csv)
    hit = tasks.loc[tasks["task_id"].astype(int) == int(task_id)]
    assert len(hit) == 1, (
        f"task_id {task_id} matches {len(hit)} rows of {tasks_csv} "
        f"(ids 0..{int(tasks['task_id'].max())})")
    return hit.iloc[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks-csv", required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--data-dir", default=None,
                    help="where the pickles live [the tasks CSV's directory]")
    ap.add_argument("--out-dir", default=None,
                    help="where checkpoints and summaries go [--data-dir]")
    a = ap.parse_args(argv)

    row = load_task(a.tasks_csv, a.task_id)
    data = a.data_dir or os.path.dirname(os.path.abspath(a.tasks_csv))
    out = a.out_dir or data
    os.makedirs(out, exist_ok=True)

    for key, value in (
            ("COST_TRAIN_PKL", os.path.join(data, str(row["train_pkl"]))),
            ("COST_VAL_PKL", os.path.join(data, str(row["val_pkl"]))),
            ("COST_SAVE_PATH", os.path.join(out, str(row["save_path"]))),
            ("COST_EPOCHS", str(int(row["epochs"]))),
            ("COST_HIDDEN", str(int(row["hidden"]))),
            ("COST_BATCH_SIZE", str(int(row["batch_size"]))),
            ("COST_LR", repr(float(row["lr"]))),
            ("COST_LAM_RANK", repr(float(row["lam_rank"]))),
            ("COST_SELECT_BY", str(row["select_by"]))):
        os.environ.setdefault(key, value)
    # 20 Sept 2026 columns (absent from older task tables -> trainer defaults)
    if "wait_weight" in row and pd.notna(row["wait_weight"]):
        os.environ.setdefault("COST_WAIT_WEIGHT", repr(float(row["wait_weight"])))
    if "rollout_limit" in row and pd.notna(row["rollout_limit"]) and str(row["rollout_limit"]) != "":
        os.environ.setdefault("COST_ROLLOUT_LIMIT", str(int(float(row["rollout_limit"]))))
    if "seed" in row and pd.notna(row["seed"]):
        os.environ.setdefault("COST_SEED", str(int(row["seed"])))
    os.environ.setdefault("COST_ALLOW_SMOKE", "0")
    assert os.environ["COST_ALLOW_SMOKE"] == "0", \
        "COST_ALLOW_SMOKE=1 admits the n=60 EVALUATION optima into training"
    for path_key in ("COST_TRAIN_PKL", "COST_VAL_PKL"):
        assert os.path.exists(os.environ[path_key]), \
            f"{path_key}={os.environ[path_key]!r} does not exist"

    import torch
    if not torch.cuda.is_available():
        assert os.environ.get("COST_ALLOW_CPU") == "1", (
            "CUDA is not available: this would train on CPU for the whole "
            "allocation. Fix the environment, or set COST_ALLOW_CPU=1 to mean it.")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"task {a.task_id}: grouping={row['grouping']} group={row['group']} "
          f"host={socket.gethostname()} gpu={gpu} torch={torch.__version__}", flush=True)

    import train_cost_setdispatch as tr
    t0 = time.time()
    res = tr.main()
    wall = time.time() - t0

    summary = dict(
        task_id=int(a.task_id), grouping=str(row["grouping"]), group=str(row["group"]),
        outsource_timing=str(row.get("outsource_timing", "")),
        canonical=str(row.get("canonical", "raw")),
        wait_weight=float(os.environ.get("COST_WAIT_WEIGHT", 1.0)),
        seed=int(os.environ.get("COST_SEED", 42)),
        select_seed=os.environ.get("COST_SELECT_SEED"),
        train_states=int(row["train_states"]), val_states=int(row["val_states"]),
        best=res["best"], best_epoch=res["best_epoch"], select_by=res["select_by"],
        save_path=res["save_path"], device=res["device"], gpu=gpu,
        torch=torch.__version__, wall_s=round(wall, 1),
        minutes_per_epoch=round(wall / 60.0 / max(1, int(os.environ["COST_EPOCHS"])), 2),
        env={k: os.environ[k] for k in COST_KEYS if k in os.environ},
        history=res["history"])
    # Several pooled arms may share an output directory; the checkpoint name
    # identifies the run, whereas the grouping name is "pooled" for all of them
    # (launch fix of 20 Sept, LAUNCH_REVIEW.md).
    checkpoint_stem = os.path.splitext(os.path.basename(res["save_path"]))[0]
    path = os.path.join(out, f"{checkpoint_stem}_train_summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"best {res['select_by']}={res['best']:.4f} @ epoch {res['best_epoch']}; "
          f"{summary['minutes_per_epoch']:.2f} min/epoch; wrote {path}", flush=True)
    return summary


if __name__ == "__main__":
    main()
