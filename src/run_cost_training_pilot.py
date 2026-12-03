"""Python entry point for the EXISTING SetDispatch train_gpu launcher.

Set DGSF_PYTHON_SCRIPT to this absolute path and COST_PILOT_PHASE to
prepare or train. No Slurm script is created or modified. All large artifacts
stay under COST_PILOT_ROOT in the user's home; original solver inputs stay intact.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_tasks(tasks, prep):
    expected = {"pooled": 1, "band": 3, "machine": 4, "band_machine": 12}
    assert tasks.groupby("grouping").size().to_dict() == expected
    assert tasks.task_id.tolist() == list(range(20)), "array row mapping changed"
    assert tasks.group.is_unique and tasks.save_path.is_unique
    assert (tasks.train_states > 0).all() and (tasks.val_states > 0).all()
    assert set(tasks.outsource_timing) == {"latest"}
    for col in ("train_pkl", "val_pkl"):
        for name in tasks[col]:
            assert Path(name).name == name and (prep / name).is_file()


def summarize_rollouts(records, results, metadata):
    import pandas as pd
    assert len(records) == len(results) and records
    rows = []
    for rec, result in zip(records, results):
        source = metadata[rec["instance_id"]]
        cost = float(result["cost"])
        expert = float(rec["expert_cost"])
        assert math.isfinite(cost) and cost >= expert - 1e-6
        rows.append(dict(instance_id=rec["instance_id"], pair_id=rec["pair_id"],
                         m=rec["m"], band=source.get("pressure_band", source.get("band")),
                         release_mode=source["release_mode"], cost=cost,
                         expert_cost=expert, gap_pct=100 * (cost-expert) / max(expert, 1),
                         n_wait=result["n_wait"], n_outsourced=result["n_outsourced"],
                         outsource_cost=result["outsource_cost"], wall_s=result["wall_s"],
                         expert_n_wait=rec["replay"]["n_wait"] if "replay" in rec else
                         sum(s["action"][0] == "wait" for s in rec["states"])))
    frame = pd.DataFrame(rows)
    metrics = ["cost", "gap_pct", "n_wait", "expert_n_wait", "n_outsourced",
               "outsource_cost", "wall_s"]
    breakdown = frame.groupby(["band", "m", "release_mode"], sort=True)[metrics].mean()
    breakdown["instances"] = frame.groupby(["band", "m", "release_mode"]).size()
    return frame, dict(instances=len(frame), means=frame[metrics].mean().to_dict(),
                       by_cell=breakdown.reset_index().to_dict("records"),
                       note="Validation only; batch-shared wall_s is throughput, not single-instance latency.")


def prepare(root):
    import pandas as pd
    import prepare_cost_training_labels as prepmod
    import train_cost_setdispatch as trainer
    root.mkdir(parents=True, exist_ok=True)
    ready = root / "ready.json"
    assert not ready.exists(), "use a fresh run directory; preparation is immutable"
    # Exercise CUDA, loss decrease, reload, and rollout before starting 20 jobs.
    trainer.self_test(save_path=str(root / "synthetic_preflight.pth"), device="cuda")
    bundle = Path(os.environ["COST_LABEL_BUNDLE"])
    subprocess.run([sys.executable, str(bundle / "collect_typeA_training.py"),
                    "--bundle-dir", str(bundle)], cwd=bundle, check=True)
    snapshot = root / "label_snapshot"
    snapshot.mkdir(exist_ok=False)
    shutil.copytree(bundle / "labels", snapshot / "labels")
    shutil.copy2(bundle / "instance_index.csv", snapshot / "instance_index.csv")
    hashes = {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob("*") if p.is_file()}
    (snapshot / "snapshot_sha256.json").write_text(json.dumps(hashes, indent=2))
    frame, _ = prepmod.read_label_frames(str(snapshot / "labels"))
    universe, source, _ = prepmod.pair_universe(
        str(snapshot / "labels"), str(snapshot / "instance_index.csv"), frame.pair_id.astype(str))
    train_pairs, val_pairs, selected = prepmod.pair_partition(universe, .2, 42, 250)
    index = pd.read_csv(snapshot / "instance_index.csv")
    expected = index[index.pair_id.isin(selected)]
    actual = frame[frame.pair_id.isin(selected)]
    missing = sorted(set(expected.instance_id) - set(actual.instance_id))
    coverage = dict(source_bundle=str(bundle), source_dataset="original training stock; no replacements",
                    selected_pairs=250, train_pairs=len(train_pairs), val_pairs=len(val_pairs),
                    expected_instances=len(expected), available_instances=len(actual),
                    missing_instance_ids=missing, pair_universe_source=source)
    (root / "coverage.json").write_text(json.dumps(coverage, indent=2))
    assert len(actual) >= .99 * len(expected), "pilot is missing over 1% of selected labels"
    assert not actual.instance_id.astype(str).str.contains("evaluation", case=False).any()
    prep = root / "pilot250"
    report = prepmod.prepare(str(snapshot / "labels"), str(prep),
        groupings=("band", "machine", "band_machine", "pooled"),
        n_pairs=250, seed=42, val_frac=.2, outsource_timing="latest", verify=True,
        index_csv=str(snapshot / "instance_index.csv"), epochs=20, hidden=128,
        batch_size=256, lr=1e-4, select_by="val_loss")
    tasks = pd.read_csv(prep / "train_tasks.csv")
    validate_tasks(tasks, prep)
    counts = {g: sum(e[s]["n_records"] for e in groups.values() for s in ("train", "val"))
              for g, groups in report["groupings"].items()}
    assert set(counts.values()) == {len(actual)}
    ready.write_text(json.dumps(dict(coverage=coverage, task_count=20,
        tasks_sha256=digest(prep / "train_tasks.csv"),
        split_sha256=digest(prep / "split_assignment.csv"),
        record_counts=counts, prepared_at=time.time()), indent=2))
    print("PILOT READY: 20 verified tasks", flush=True)


def train(root):
    import pandas as pd
    import torch
    import run_cost_train_task as runner
    import train_cost_setdispatch as trainer
    from make_cost_labels import load_records
    from cost_setdispatch_policy import TrajectoryDataset, load_checkpoint, record_instance, rollout
    ready = json.loads((root / "ready.json").read_text())
    prep = root / "pilot250"
    tasks_path = prep / "train_tasks.csv"
    assert digest(tasks_path) == ready["tasks_sha256"]
    assert digest(prep / "split_assignment.csv") == ready["split_sha256"]
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    row = runner.load_task(str(tasks_path), task_id)
    out = prep / "checkpoints"
    assert not (out / str(row.save_path)).exists(), "refusing to overwrite an existing checkpoint"
    summary = runner.main(["--tasks-csv", str(tasks_path), "--task-id", str(task_id),
                           "--out-dir", str(out)])
    assert math.isfinite(summary["best"]) and summary["best_epoch"] is not None
    assert all(math.isfinite(float(r[k])) for r in summary["history"]
               for k in ("train_loss", "val_loss", "train_top1", "val_top1"))
    device = torch.device("cuda")
    model, checkpoint = load_checkpoint(summary["save_path"], device)
    assert checkpoint["meta"]["epoch"] == summary["best_epoch"]
    records = load_records(str(prep / str(row.val_pkl)))
    # Never use the trainer's returned final-epoch weights for these diagnostics.
    results = rollout(model, [record_instance(r) for r in records], device, batch_size=256)
    metadata = pd.read_csv(root / "label_snapshot" / "instance_index.csv").set_index("instance_id").to_dict("index")
    frame, diagnostics = summarize_rollouts(records, results, metadata)
    diagnostics["by_m_imitation"] = {}
    for m in sorted({r["m"] for r in records}):
        ds = TrajectoryDataset([r for r in records if r["m"] == m])
        loader = trainer._loader(ds, 256, False, 42, 0, 2, device)
        diagnostics["by_m_imitation"][m] = trainer._epoch(model, loader, device, .2, True)
    frame.to_csv(out / f"{row['group']}_validation_rollouts.csv", index=False)
    summary["validation_diagnostics"] = diagnostics
    summary["coverage"] = ready["coverage"]
    summary["checkpoint_sha256"] = digest(summary["save_path"])
    summary["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    (out / f"{row['group']}_train_summary.json").write_text(json.dumps(summary, indent=2))
    print("PILOT TASK COMPLETE: checkpoint reload and validation rollouts passed", flush=True)


def main():
    import torch
    assert os.environ.get("SLURM_JOB_ID"), "run computation through Slurm"
    assert torch.cuda.is_available(), "CUDA must be available; CPU fallback is forbidden"
    print(f"CUDA preflight: torch={torch.__version__}, GPU={torch.cuda.get_device_name(0)}", flush=True)
    root = Path(os.environ["COST_PILOT_ROOT"]).resolve()
    assert str(root).startswith("/home/dz5430/"), "keep this pilot in the user's home"
    phase = os.environ["COST_PILOT_PHASE"]
    if phase == "prepare":
        prepare(root)
    elif phase == "train":
        train(root)
    else:
        raise ValueError(f"unknown phase: {phase}")


if __name__ == "__main__":
    main()
