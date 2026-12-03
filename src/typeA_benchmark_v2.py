"""Paired Type-A instances with independent temporal and price controls.

The existing v1 generator/data are retained for reproducibility. See
TYPE_A_V2_DESIGN.md for the construction and experimental interpretation.
"""
import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from PMS_cost_instances import default_gamma

ROOT = Path(__file__).resolve().parent
VERSION = "typeA-v2.0"
QUOTE_FILE = "outsourcing_quotes_typeA_v2.csv"
TRACKS = ("fixed_workload", "pressure_calibration")
RELEASE_MODES = ("zero", "perturbed")


def load_reference(root=ROOT):
    """Validate nested catalogs and frozen product quotes; return reference data."""
    root = Path(root)
    catalogs = {m: pd.read_csv(root / f"products_{m}m_unrelated.csv")
                for m in range(2, 6)}
    master = catalogs[5]
    ids = master.product_id.to_numpy(dtype=int)
    if len(set(ids)) != len(ids):
        raise ValueError("Product identifiers must be unique")
    for m, frame in catalogs.items():
        pd.testing.assert_frame_equal(frame, master.iloc[:, :m + 1])
    p = master.iloc[:, 1:].to_numpy(dtype=int)
    if np.any(p <= 0):
        raise ValueError("Processing times must be positive")
    gamma = np.array(default_gamma("S2", p.mean(axis=0)))
    c = np.maximum(1, np.rint(p * gamma)).astype(int)
    quotes = pd.read_csv(root / QUOTE_FILE).set_index("product_id")
    if not quotes.index.is_unique or set(quotes.index) != set(ids):
        raise ValueError("Frozen quotes must cover each product exactly once")
    quotes = quotes.loc[ids]
    if not (np.array_equal(quotes.reference_cost_m1, c[:, 0]) and
            np.array_equal(quotes.reference_cost_m2, c[:, 1]) and
            np.array_equal(quotes.reference_base, c[:, :2].max(axis=1)) and
            np.array_equal(quotes.alpha2_quote, 2 * quotes.reference_base)):
        raise ValueError("Catalog differs from the frozen pricing reference; version it explicitly")
    names = [f"products_{m}m_unrelated.csv" for m in range(2, 6)] + [QUOTE_FILE]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in names}
    return dict(ids=ids, p=p, c=c, gamma=gamma,
                quote_base=quotes.reference_base.to_numpy(dtype=int), hashes=hashes)


def pair_seed(split, n, replicate):
    """Seeds exclude machine count, window scale, release mode, and price."""
    if split not in ("calibration", "evaluation", "training"):
        raise ValueError("split must be calibration, evaluation, or training")
    if n < 1 or replicate < 0:
        raise ValueError("n must be positive and replicate nonnegative")
    key = f"{VERSION}|{split}|n{n}|replicate{replicate}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def make_instance(reference, *, n, m, replicate=0, split="calibration",
                  window_scale=1.0, release_mode="perturbed", alpha_out=2.0,
                  track="fixed_workload", release_jitter=0.25,
                  deadline_jitter=0.20):
    """Create one reproducible row, retaining the downstream solver CSV schema.

    Positive release perturbations and the floor on deadlines are computed from
    the full five-machine reference, even for smaller active machine sets.
    Thus switching to zero releases or adding a machine in fixed_workload
    leaves deadlines and external prices unchanged.
    """
    if m not in (2, 3, 4, 5) or n < 1 or int(n) != n or int(replicate) != replicate:
        raise ValueError("Use integer n >= 1, replicate >= 0, and m in 2..5")
    if track not in TRACKS or release_mode not in RELEASE_MODES:
        raise ValueError("Unknown comparison track or release mode")
    if not np.isfinite(window_scale) or window_scale <= 0:
        raise ValueError("window_scale must be finite and positive")
    if not np.isfinite(alpha_out) or alpha_out <= 0:
        raise ValueError("alpha_out must be finite and positive")
    if not (np.isfinite(release_jitter) and release_jitter >= 0 and
            np.isfinite(deadline_jitter) and 0 <= deadline_jitter < 1):
        raise ValueError("Require release_jitter >= 0 and 0 <= deadline_jitter < 1")
    seed = pair_seed(split, n, replicate)
    streams = np.random.SeedSequence(seed).spawn(3)
    job_rng, release_rng, deadline_rng = [np.random.Generator(np.random.PCG64(s))
                                          for s in streams]
    picks = job_rng.integers(0, len(reference["ids"]), size=n)
    full_p = reference["p"][picks]
    p = full_p[:, :m]
    c = reference["c"][picks, :m]
    e = np.maximum(1, np.rint(alpha_out * reference["quote_base"][picks])).astype(int)
    release_horizon = full_p[:, :2].min(axis=1).sum() / 2.0
    latent_r = np.maximum(0, np.rint(release_horizon * release_jitter *
                                   release_rng.uniform(-1, 1, size=n))).astype(int)
    latent_r[0] = 0
    reference_m = 2 if track == "fixed_workload" else m
    window_horizon = full_p[:, :reference_m].min(axis=1).sum() / reference_m
    base_window = window_horizon * deadline_rng.uniform(
        1 - deadline_jitter, 1 + deadline_jitter, size=n)
    window = np.maximum(full_p.max(axis=1), np.ceil(window_scale * base_window)).astype(int)
    d = latent_r + window
    r = latent_r if release_mode == "perturbed" else np.zeros(n, dtype=int)
    horizon = int(d.max() - r.min())
    fingerprint = hashlib.sha256("".join(reference["hashes"].values()).encode()).hexdigest()
    pair_id = f"{split}_n{n}_rep{replicate:03d}"
    row = dict(generator_version=VERSION, pair_id=pair_id, seed=seed,
               split=split, replicate=int(replicate), scenario="S2", theta_type="A",
               release_mode=release_mode, comparison_track=track,
               m=m, I=n, window_scale=float(window_scale),
               window_reference_m=reference_m, release_reference_m=2,
               release_jitter=float(release_jitter), deadline_jitter=float(deadline_jitter),
               cost_mode="rate", out_mode="fixed_product_reference",
               alpha_out=float(alpha_out), quote_reference=QUOTE_FILE,
               reference_sha256=fingerprint, product_id=reference["ids"][picks].tolist(),
               rho=r.tolist(), eps=d.tolist(), out_cost=e.tolist(),
               opt_work=int(p.min(axis=1).sum()), horizon=horizon,
               load_eff=float(p.min(axis=1).sum() / (m * horizon)))
    for j in range(m):
        row[f"tau_m{j + 1}"] = p[:, j].tolist()
        row[f"cost_m{j + 1}"] = c[:, j].tolist()
    return row


def arrays(row):
    """Read either an in-memory row or the list fields round-tripped through CSV."""
    def vector(key):
        x = row[key]
        return np.asarray(ast.literal_eval(x) if isinstance(x, str) else x, dtype=int)
    n, m = int(row["I"]), int(row["m"])
    r, d, e = (vector(k) for k in ("rho", "eps", "out_cost"))
    p = np.column_stack([vector(f"tau_m{j + 1}") for j in range(m)])
    c = np.column_stack([vector(f"cost_m{j + 1}") for j in range(m)])
    if (p.shape != (n, m) or c.shape != (n, m) or
            any(x.shape != (n,) for x in (r, d, e)) or
            np.any(p <= 0) or np.any(r < 0) or np.any(d <= r) or
            np.any(e < 0) or np.any(c < 0)):
        raise ValueError("Invalid instance arrays")
    return r, d, p, c, e
