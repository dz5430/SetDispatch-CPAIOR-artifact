"""Check the paper v3 data inventory and the two main tables."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"


def main():
    manifest = json.loads((PAPER / "manifest.json").read_text())
    for entry in manifest:
        with (PAPER / entry["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"File hash differs: {entry['path']}")
    audit = pd.read_csv(PAPER / "manuscript_cells.csv", dtype={"printed": str})
    costs = pd.read_csv(ROOT / "results/per_instance.csv")
    pivot = costs.pivot(index=["cost_structure", "instance_id", "n", "m"], columns="method", values="cost")
    methods = ["H", "IG100", "Baseline", "DAgger", "DAgger+LI"]  # column order of Table 2
    gaps = 100 * (pivot[methods].sub(pivot.MIP12h, axis=0).div(pivot.MIP12h, axis=0))
    comparisons = pd.read_csv(PAPER / "decomposition/paired_cost_decomposition.csv.gz")
    if len(comparisons) != 96000 or len(pivot) != 12000:
        raise ValueError("Incomplete case coverage")
    components = ["total_gain_ref_pp", "set_gain_ref_pp", "common_machine_gain_ref_pp"]
    means = comparisons.groupby(["regime", "comparator", "target"])[components].mean()
    checks = {}
    for regime in ["old", "new"]:
        for dim in ["n", "m"]:
            for level, group in gaps.xs(regime).groupby(level=dim):
                for i, value in enumerate(group.mean(), 1):
                    checks["Quality", f"{regime} {dim}={level} column {i}"] = value
        for before, after in [("Baseline", "DAgger"), ("DAgger", "DAgger+LI"), ("IG100", "DAgger+LI")]:
            total, changed_set, common = means.loc[(regime, before, after)]
            for i, value in enumerate([total, changed_set, common, 100 * changed_set / total], 1):
                checks["Cost decomposition", f"{regime} {before} to {after} column {i}"] = value
    table = audit[audit.section.isin(["Quality", "Cost decomposition"])]
    if len(table) != 114 or set(zip(table.section, table.measure)) != checks.keys():
        raise ValueError("Unexpected manuscript cell inventory")
    for row in table.itertuples():
        calculated = checks[row.section, row.measure]
        decimal_places = len(row.printed.partition(".")[2])
        if not np.isclose(calculated, float(row.printed), rtol=0, atol=0.5 * 10**-decimal_places + 1e-10):
            raise ValueError(f"{row.measure}: calculated {calculated}, printed {row.printed}")
    print(f"PASS: {len(manifest)} data files verified; 90 quality and 24 decomposition cells reproduced.")


if __name__ == "__main__":
    main()
