# -*- coding: utf-8 -*-
"""Controlled pooled-model arms on the pilot's frozen label snapshot
(branch plan-safe-labels, 20-21 Sept 2026).

ROUND 1 (default table, 20 Sept; results in the project state doc):

    arm  canonical    wait_weight  seed  pairs   result (overall / loose / mid / tight gap)
    A    raw          1.0          42    250     12.57 / 26.68 / 6.58 / 4.45
    W    raw          0.1          42    250      4.86 /  7.26 / 4.42 / 2.90
    B1   semi_active  1.0          42    250      3.29 /  2.31 / 4.74 / 2.80   <- winner
    B2   plan_safe    1.0          42    250      4.37 /  3.37 / 6.44 / 3.30

ROUND 2 (COST_EXP_ARMS=round2_arms.json, 21 Sept): seed replicates of B1 and
B2 (43, 44), a data-scaling probe for B1 (500 and 1,000 pairs), and B1 with
wait weight 0.5. Arms may REUSE the pickles of an earlier run (`reuse_from`),
so seed replicates train on byte-identical records.

An arm is a dict {arm, canonical, wait_weight, seed, n_pairs, epochs?,
reuse_from?}. Everything not named is the pilot's pooled configuration:
hidden 128, batch 256, lr 1e-4, CE + 0.2 rank, `latest`, selection by lowest
mean rollout cost on a stratified 300-instance subset of the arm's validation
set, drawn with COST_SELECT_SEED (42 for every arm, so seeds are selected on
the same subset), evaluated every epoch.

Partition guarantees (prepare_cost_training_labels.pair_partition): the pilot's
50 validation families are a PREFIX of every larger arm's validation set and
its 200 training families a prefix of every larger training set, so all arms
are comparable on the pilot's 1,200 validation instances -- which is what the
train phase reports as `pilot_subset` and what the diagnosis runs on.

Python entry point for the EXISTING SetDispatch train_gpu launcher, as
run_cost_training_pilot.py: DGSF_PYTHON_SCRIPT = this file, COST_EXP_PHASE =
prepare | train, SLURM_ARRAY_TASK_ID = arm index. Environment:

    COST_EXP_ROOT        run directory under /home/dz5430
    COST_PILOT_SNAPSHOT  the pilot's frozen labels: <pilot>/artifacts/label_snapshot
    COST_PILOT_READY     the pilot's <pilot>/artifacts/ready.json (split sha256)
    COST_PILOT_SPLIT     a split_assignment.csv carrying the pilot's partition
                         (round 1: <round1>/artifacts/arms/A/split_assignment.csv)
    COST_EXP_ARMS        [optional] json list of arms; default = round 1
    COST_EXP_PHASE       prepare | train

Per arm the train phase writes under <root>/checkpoints/: <arm>.pth,
<arm>_train_summary.json (history with rollout cost per epoch, selected epoch,
label statistics, full-validation and pilot-subset gaps by band),
<arm>_validation_rollouts.csv, <arm>_diagnosis/ (diagnose_rollouts.py on the
pilot subset: base / nondelay / out_dead_only / nondelay_dead / oracle_veto).
Read the results with analyze_cost_arms.py.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

DEFAULT_ARMS = [
    dict(arm="A", canonical="raw", wait_weight=1.0, seed=42, n_pairs=250),
    dict(arm="W", canonical="raw", wait_weight=0.1, seed=42, n_pairs=250),
    dict(arm="B1", canonical="semi_active", wait_weight=1.0, seed=42, n_pairs=250),
    dict(arm="B2", canonical="plan_safe", wait_weight=1.0, seed=42, n_pairs=250),
]
COMMON = dict(epochs=20, hidden=128, batch_size=256, lr=1e-4, val_frac=0.2,
              outsource_timing="latest", select_by="rollout_cost", rollout_limit=300)
PARTITION_SEED = 42        # the pair partition is always the pilot's shuffle
PILOT_PAIRS = int(os.environ.get("COST_PILOT_PAIRS", 250))   # size of the pilot's selection
DEVICE = os.environ.get("COST_EXP_DEVICE", "cuda")            # tests only: "cpu"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_arms():
    path = os.environ.get("COST_EXP_ARMS")
    arms = json.loads(Path(path).read_text()) if path else [dict(a) for a in DEFAULT_ARMS]
    names = [a["arm"] for a in arms]
    assert len(names) == len(set(names)), f"duplicate arm names {names}"
    for a in arms:
        for key in ("arm", "canonical", "wait_weight", "seed", "n_pairs"):
            assert key in a, f"arm {a} lacks {key}"
        a.setdefault("epochs", COMMON["epochs"])
        a.setdefault("reuse_from", None)
    return arms


def verify_snapshot(snapshot):
    """The pilot froze its labels with a sha256 manifest; refuse anything else."""
    manifest = json.loads((snapshot / "snapshot_sha256.json").read_text())
    for rel, sha in manifest.items():
        assert digest(snapshot / rel) == sha, f"label snapshot changed: {rel}"
    assert (snapshot / "labels").is_dir() and (snapshot / "instance_index.csv").is_file()
    return manifest


def pilot_partition():
    import pandas as pd
    sp = pd.read_csv(os.environ["COST_PILOT_SPLIT"])
    return (set(sp.loc[sp.split == "train", "pair_id"].astype(str)),
            set(sp.loc[sp.split == "val", "pair_id"].astype(str)))


def check_nested(split_csv, pilot_train, pilot_val, n_pairs, pilot_sha):
    """250 pairs -> byte-identical to the pilot's partition; more pairs -> the
    pilot's families must be a subset on each side (never a val family in train)."""
    import pandas as pd
    if int(n_pairs) == PILOT_PAIRS:
        assert digest(split_csv) == pilot_sha, f"{split_csv}: partition differs from the pilot's"
        return
    sp = pd.read_csv(split_csv)
    train = set(sp.loc[sp.split == "train", "pair_id"].astype(str))
    val = set(sp.loc[sp.split == "val", "pair_id"].astype(str))
    assert pilot_val <= val and pilot_train <= train, \
        f"{split_csv}: the pilot's families are not nested in this partition"
    assert not (val & train)


def prepare(root):
    import pandas as pd
    import prepare_cost_training_labels as prepmod
    import train_cost_setdispatch as trainer
    root.mkdir(parents=True, exist_ok=True)
    ready = root / "ready.json"
    assert not ready.exists(), "use a fresh run directory; preparation is immutable"
    trainer.self_test(save_path=str(root / "synthetic_preflight.pth"), device=DEVICE)

    arms = load_arms()
    snapshot = Path(os.environ["COST_PILOT_SNAPSHOT"]).resolve()
    manifest = verify_snapshot(snapshot)
    pilot_ready = json.loads(Path(os.environ["COST_PILOT_READY"]).read_text())
    pilot_train, pilot_val = pilot_partition()

    arms_dir = root / "arms"
    arms_dir.mkdir(exist_ok=False)
    prepared = {}       # (canonical, n_pairs) -> directory holding the pickles
    tasks = []
    for a in arms:
        out = arms_dir / a["arm"]
        key = (a["canonical"], int(a["n_pairs"]))
        if a["reuse_from"]:
            src = Path(a["reuse_from"]).resolve()
            stats = json.loads((src / "label_stats.json").read_text())
            assert stats["canonical"] == a["canonical"], \
                f"{a['arm']}: reuse_from holds {stats['canonical']} labels, arm wants {a['canonical']}"
            assert (src / "pooled_train.pkl").is_file() and (src / "pooled_val.pkl").is_file()
            check_nested(src / "split_assignment.csv", pilot_train, pilot_val, a["n_pairs"],
                         pilot_ready["split_sha256"])
            prepared.setdefault(key, src)
        if key in prepared:
            src = prepared[key]
            shutil.copytree(src, out, ignore=shutil.ignore_patterns("*.pkl", "*.pth"))
            table = pd.read_csv(out / "train_tasks.csv")
            data_dir = src
        else:
            report = prepmod.prepare(
                str(snapshot / "labels"), str(out), groupings=("pooled",),
                index_csv=str(snapshot / "instance_index.csv"), verify=True,
                canonical=a["canonical"], wait_weight=a["wait_weight"],
                seed=PARTITION_SEED, n_pairs=int(a["n_pairs"]), **COMMON)
            check_nested(out / "split_assignment.csv", pilot_train, pilot_val, a["n_pairs"],
                         pilot_ready["split_sha256"])
            stats = report["groupings"]["pooled"]["pooled"]
            (out / "label_stats.json").write_text(json.dumps(
                dict(canonical=a["canonical"], n_pairs=int(a["n_pairs"]),
                     train=stats["train"], val=stats["val"]), indent=2))
            table = pd.read_csv(out / "train_tasks.csv")
            prepared[key] = out
            data_dir = out
        assert len(table) == 1 and table.grouping.iloc[0] == "pooled"
        table["wait_weight"] = a["wait_weight"]
        table["seed"] = int(a["seed"])
        table["epochs"] = int(a["epochs"])
        table["save_path"] = f"{a['arm']}.pth"
        table.to_csv(out / "train_tasks.csv", index=False)
        tasks.append(dict(task_id=len(tasks), arm=a["arm"], canonical=a["canonical"],
                          wait_weight=a["wait_weight"], seed=int(a["seed"]),
                          n_pairs=int(a["n_pairs"]), epochs=int(a["epochs"]),
                          arm_dir=str(out), data_dir=str(data_dir),
                          tasks_sha256=digest(out / "train_tasks.csv")))
    pd.DataFrame(tasks).to_csv(root / "experiment_tasks.csv", index=False)
    # A seed alone changes the selected instances when the validation pool grows.
    # Freeze the original pilot's 300 selection IDs and reuse their exact order.
    from make_cost_labels import load_records
    first_table = pd.read_csv(Path(tasks[0]["arm_dir"]) / "train_tasks.csv")
    first_records = load_records(str(Path(tasks[0]["data_dir"]) / first_table.val_pkl.iloc[0]))
    pilot_records = [r for r in first_records if str(r["pair_id"]) in pilot_val]
    assert {str(r["pair_id"]) for r in pilot_records} == pilot_val
    selected = trainer.stratified_indices(pilot_records, COMMON["rollout_limit"],
                                          seed=int(os.environ.get("COST_SELECT_SEED", 42)))
    selection_path = root / "selection_instance_ids.json"
    selection_path.write_text(json.dumps([pilot_records[i]["instance_id"] for i in selected], indent=2))
    ready.write_text(json.dumps(dict(
        snapshot=str(snapshot), snapshot_files=len(manifest),
        pilot_ready=os.environ["COST_PILOT_READY"], pilot_split=os.environ["COST_PILOT_SPLIT"],
        split_sha256=pilot_ready["split_sha256"], arms=tasks, common=COMMON,
        select_seed=os.environ.get("COST_SELECT_SEED"),
        selection_ids_sha256=digest(selection_path), prepared_at=time.time()), indent=2))
    print(f"EXPERIMENT READY: {len(tasks)} arms", flush=True)


def _band_table(frame):
    cols = ["gap_pct", "n_wait", "expert_n_wait", "n_outsourced"]
    t = frame.groupby("band")[cols].mean().round(3).to_dict("index")
    t["all"] = frame[cols].mean().round(3).to_dict()
    t["all"].update(n=int(len(frame)), median_gap_pct=round(float(frame.gap_pct.median()), 3),
                    p90_gap_pct=round(float(frame.gap_pct.quantile(0.9)), 3),
                    max_gap_pct=round(float(frame.gap_pct.max()), 3),
                    optimal_share=round(float((frame.gap_pct <= 1e-9).mean()), 4))
    return t


def train(root):
    import pandas as pd
    tasks = pd.read_csv(root / 'experiment_tasks.csv')
    task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
    row = tasks.loc[tasks.task_id == task_id].iloc[0]
    # The feature version controls widths at import time, before importing policy/trainer.
    os.environ['COST_FEATURES'] = str(row.get('features', 'v2'))
    for col, key in [('forced_weight', 'COST_FORCED_WEIGHT'), ('semantic_weight', 'COST_SEMANTIC_WEIGHT'),
                     ('dagger_weight', 'COST_DAGGER_WEIGHT'), ('dagger_pkl', 'COST_DAGGER_PKL'),
                     ('forced_train_pkl', 'COST_FORCED_TRAIN_PKL'), ('forced_val_pkl', 'COST_FORCED_VAL_PKL'),
                     ('slack_cache', 'COST_SLACK_CACHE')]:
        if col in row and pd.notna(row[col]):
            os.environ[key] = str(row[col])
    import torch
    import run_cost_train_task as runner
    from cost_setdispatch_policy import load_checkpoint, record_instance, rollout
    from make_cost_labels import load_records
    from run_cost_training_pilot import summarize_rollouts
    import diagnose_rollouts as diag

    ready = json.loads((root / "ready.json").read_text())
    tasks = pd.read_csv(root / "experiment_tasks.csv")
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    row = tasks.loc[tasks.task_id == task_id].iloc[0]
    arm_dir, data_dir = Path(row.arm_dir), Path(row.data_dir)
    assert digest(arm_dir / "train_tasks.csv") == row.tasks_sha256
    out = root / "checkpoints"
    out.mkdir(exist_ok=True)
    assert not (out / f"{row.arm}.pth").exists(), "refusing to overwrite an existing checkpoint"
    _, pilot_val = pilot_partition()

    os.environ.setdefault("COST_LOG_EVERY", "1")
    selection_path = root / "selection_instance_ids.json"
    assert digest(selection_path) == ready["selection_ids_sha256"]
    os.environ["COST_SELECT_IDS"] = str(selection_path)
    summary = runner.main(["--tasks-csv", str(arm_dir / "train_tasks.csv"), "--task-id", "0",
                           "--data-dir", str(data_dir), "--out-dir", str(out)])
    assert math.isfinite(summary["best"]) and summary["best_epoch"] is not None
    assert summary["canonical"] == row.canonical
    assert abs(summary["wait_weight"] - float(row.wait_weight)) < 1e-12
    assert summary["seed"] == int(row.seed)

    device = torch.device(DEVICE)
    model, checkpoint = load_checkpoint(summary["save_path"], device)
    assert checkpoint["meta"]["epoch"] == summary["best_epoch"]
    assert checkpoint["meta"]["canonical"] == row.canonical
    assert checkpoint["meta"]["selection_ids"] == json.loads(selection_path.read_text())
    val_pkl = pd.read_csv(arm_dir / "train_tasks.csv").val_pkl.iloc[0]
    records = load_records(str(data_dir / str(val_pkl)))
    # full validation rollout of the SELECTED checkpoint (never the final weights)
    results = rollout(model, [record_instance(r) for r in records], device, batch_size=256)
    snapshot = Path(ready["snapshot"])
    metadata = pd.read_csv(snapshot / "instance_index.csv").set_index("instance_id").to_dict("index")
    frame, diagnostics = summarize_rollouts(records, results, metadata)
    frame["pilot_val"] = frame.pair_id.astype(str).isin(pilot_val)
    frame.to_csv(out / f"{row.arm}_validation_rollouts.csv", index=False)
    pilot_frame = frame[frame.pilot_val]
    assert len(pilot_frame) > 0, "no pilot validation families in this arm's validation set"
    diagnostics["by_band"] = _band_table(frame)
    diagnostics["pilot_subset"] = _band_table(pilot_frame)

    # step-1 diagnosis on the pilot's validation instances (comparable across arms)
    pilot_records = [r for r in records if str(r["pair_id"]) in pilot_val]
    sols = [dict(instance_id=r["instance_id"], band=metadata[r["instance_id"]].get(
                     "pressure_band", metadata[r["instance_id"]].get("band")),
                 m=int(r["m"]), release_mode=metadata[r["instance_id"]]["release_mode"],
                 inst=record_instance(r), alloc=list(r["alloc"]), starts=list(r["starts"]),
                 cost=int(r["expert_cost"])) for r in pilot_records]
    ranker = diag.TorchRanker(summary["save_path"], device=DEVICE)
    diag_dir = out / f"{row.arm}_diagnosis"
    diag_dir.mkdir(exist_ok=True)
    frames, outsource_frames = [], []
    for arm_name in diag.ARMS:
        df, do = diag.run_arm(arm_name, sols, ranker, batch_size=256, verbose=False)
        frames.append(df)
        outsource_frames.append(do)
    per_inst = pd.concat(frames, ignore_index=True)
    per_inst.to_csv(diag_dir / "per_instance.csv", index=False)
    # per-job outsourcing rows of every decode variant (launch fix of 20 Sept)
    kept = [f for f in outsource_frames if len(f)]
    (pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()).to_csv(
        diag_dir / "per_outsource.csv", index=False)
    diag_summary = diag.summarize(per_inst)
    diag_summary.to_csv(diag_dir / "summary.csv")
    diagnostics["diagnosis_by_arm_band"] = {
        f"{a}|{b}": v for (a, b), v in diag_summary.round(3).to_dict("index").items()}
    base = per_inst[per_inst.arm == "base"].set_index("instance_id")
    trainer_cost = pilot_frame.set_index("instance_id").loc[base.index, "cost"]
    n_disagree = int((base.cost.values != trainer_cost.values).sum())
    diagnostics["diagnosis_base_vs_rollout_disagreements"] = n_disagree
    # identical features and weights; only an exact logit tie could differ
    assert n_disagree <= 0.01 * len(base), \
        f"diagnosis base arm disagrees with rollout() on {n_disagree} instances"

    label_stats = json.loads((arm_dir / "label_stats.json").read_text())
    summary.update(arm=row.arm, n_pairs=int(row.n_pairs), validation_diagnostics=diagnostics,
                   features=os.environ['COST_FEATURES'],
                   label_stats=label_stats, checkpoint_sha256=digest(summary["save_path"]),
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                   split_sha256=ready["split_sha256"],
                   pilot_subset_n=int(len(pilot_frame)), val_n=int(len(frame)))
    (out / f"{row.arm}_train_summary.json").write_text(json.dumps(summary, indent=2))
    ps = diagnostics["pilot_subset"]
    print(f"ARM {row.arm} COMPLETE: seed {row.seed}, {row.n_pairs} pairs, selected epoch "
          f"{summary['best_epoch']}; pilot-subset gap {ps['all']['gap_pct']:.2f} % "
          f"(loose {ps.get('loose', {}).get('gap_pct', float('nan')):.2f}, "
          f"mid {ps.get('mid', {}).get('gap_pct', float('nan')):.2f}, "
          f"tight {ps.get('tight', {}).get('gap_pct', float('nan')):.2f}); "
          f"full val {diagnostics['by_band']['all']['gap_pct']:.2f} % on {len(frame)}", flush=True)


def main():
    import torch
    assert os.environ.get("SLURM_JOB_ID"), "run computation through Slurm"
    assert torch.cuda.is_available(), "CUDA must be available; CPU fallback is forbidden"
    print(f"CUDA preflight: torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}", flush=True)
    root = Path(os.environ["COST_EXP_ROOT"]).resolve()
    assert str(root).startswith("/home/dz5430/"), "keep this experiment in the user's home"
    phase = os.environ["COST_EXP_PHASE"]
    if phase == "prepare":
        prepare(root)
    elif phase == "train":
        train(root)
    else:
        raise ValueError(f"unknown phase: {phase}")


if __name__ == "__main__":
    main()
