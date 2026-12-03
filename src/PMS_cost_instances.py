# -*- coding: utf-8 -*-
"""
Legacy/general instance generator for cost-objective PMS with hard deadlines + outsourcing.

For the revised paired Type-A benchmark, use typeA_benchmark_v2.py through
Stage1_typeA_generate.py. The legacy numerical behavior here is preserved.

Jobs are sampled from a PRODUCT CATALOG (products_2m_*.csv), exactly as in
PMS_instances_newdef.py, and a parallelogram geometry (theta stagger, sigma
window, jitter) is used. Type A can have positive release jitter. eps is now a HARD deadline.

Scenario = which catalog you point at (M1 = OLD machine, M2 = NEW machine):
  S1 (efficiency upgrade): products_2m_identical.csv (same times both machines)
  S2 (speed upgrade)     : products_2m_unrelated.csv (job-dependent speedups,
                           incl. reversals — headline unrelated case)
  S2-related (optional)  : products_2m_related.csv (uniform ~1.9x speedup,
                           Q-like intermediate family)
Smoke-calibrated tightness (1-4 of 15 jobs outsourced): S1 ~0.6, S2 ~0.55.

Cost model. Three cost bases are supported; which one the paper adopts is
settled empirically by the Stage-1 pilot.
  cost_mode="rate"  : c_ij = round(gamma_j * tau_ij).           [DEFAULT]
      Follows the machine-usage-cost literature (variable cost proportional
      to time on machine).
      S1: gamma = (gamma_old, gamma_new) with gamma_new < gamma_old
          -> new machine cheaper at equal speed.
      S2: gamma_new > gamma_old * (mean p_old / mean p_new)
          -> a higher catalog-MEAN cost; individual product costs can be lower.
      Pass gamma explicitly, or leave None for scenario defaults.
  cost_mode="gap_d" : per-(job, machine) costs, GAP type-D style
      c_ij = max(1, round(gamma_scale * (p_max + 1 - tau_ij) + U(-2, 2)))
      (inversely correlated with processing time; stress family).
  cost_mode="flat"  : c_ij ~ iid integer U{flat_lo..flat_hi}, INDEPENDENT of
      tau_ij. Cost and time carry no shared structure, so the assignment
      trade-off is purely capacity-vs-price.

Outsourcing (out_mode):
  "alpha" : e_i = round(alpha_out * max_j c_ij)                 [DEFAULT]
  "const" : e_i = e_const for every job (pairs with cost_mode="flat")

New knobs vs the legacy generator: tightness (scales sigma; < 1 = tighter
deadlines), alpha_out, out_mode/e_const, flat_lo/flat_hi.

DEADLINE WINDOW: `tightness` vs `load` (Sept 2026)
--------------------------------------------------
Two ways to set the processing-window width sigma.

  tightness (legacy, unchanged, bit-for-bit reproducible)
      sigma = sigma_factor * (mean_ij tau_ij) * I/m * tightness
      Scales with the catalog MEAN. The realised capacity ratio then depends
      on mean_i(min_j tau_ij) / mean_ij(tau_ij), which falls as machines are
      added: at a shared tightness=1.0 and type A the unrelated catalogs sit
      at L = 1.45 (m=2), 1.36 (m=3), 1.31 (m=4), 1.26 (m=5). A grid built on
      shared raw tightness therefore confounds machine count with deadline
      regime -- which is why Stage1_calibrate_tightness.py had to re-calibrate
      tightness separately in every cell.

  load (new; pass `load=L` and `tightness` is ignored)
      sigma = sum_i min_j tau_ij / ( m * L * (1 + jitter_frac) )
      chosen so that the realised prefix-capacity ratio at the LAST deadline,

          L_eff = sum_i min_j tau_ij / ( m * (max_i eps_i - min_i rho_i) )

      approximates L. Rounding, jitter, and window floors affect realized load.
      A realized L_eff > 1 certifies forced infeasibility:
      every in-house job must finish by its own deadline, so the kept work can
      never exceed m * (max eps - min rho). Hence at L_eff > 1 at least a fraction
      (1 - 1/L_eff) of the optimistic work cannot be finished in house on time.
      This workload ratio does not establish equal scheduling difficulty across
      machine counts or catalogs, nor a cost-optimal outsourcing fraction.

      Note the (1 + jitter_frac) term: deadline jitter pushes the last deadline
      out to ~sigma*(1+jitter_frac), and that horizon -- not sigma -- is the
      machine time actually available. Omitting it overstates the load by 25%.

Each row records `sigma`, `horizon`, `opt_work` and the realised `load_eff`,
so any instance file is self-describing about its deadline regime.

CSV schema = legacy (I, rho, eps, tau_m1..tau_mK) + cost_m1..cost_mK,
out_cost, plus a `seed` column and the generating-cell metadata. Each
instance can be regenerated using its recorded seed together with the original
catalog, configuration, and generator version via `make_instance`.

NOTE ON REPRODUCIBILITY: per-instance seeding (added Sept 2026) replaced the
legacy single-stream scheme, in which an instance depended on how many
instances preceded it in the same call. Instance files generated before that
change -- `Cost_instances_2m_15_S1_smoke.csv`,
`Cost_instances_2m_15_S2_smoke.csv` and its `_solved` companion -- are NOT
reproducible by this code path and are kept on disk as the reference data
for the myopic-dispatcher regression gate.
"""

import numpy as np
import pandas as pd

THETA_ALIAS = {"A": "max", "B": "min", "C": "mid"}


# ---------- Geometry (verbatim logic from PMS_instances_newdef) ----------
def generate_perfect_parallelogram(I, theta, sigma):
    rho_perfect = np.zeros(I, dtype=float)
    eps_perfect = np.zeros(I, dtype=float)
    if theta == np.pi / 2:
        rho_perfect[:] = 0.0
    else:
        stagger_increment = 1.0 / np.tan(theta)
        for i in range(I):
            rho_perfect[i] = i * stagger_increment
    for i in range(I):
        eps_perfect[i] = rho_perfect[i] + sigma
    return rho_perfect, eps_perfect


def add_fluctuations(rho_perfect, eps_perfect, I, dev1, dev2, min_window, rng):
    dev1_int = int(max(0, dev1))
    dev2_int = int(max(0, dev2))
    rho = rho_perfect.copy()
    eps = eps_perfect.copy()
    for i in range(I):
        if i > 0 and dev2_int > 0:
            rho[i] = max(0.0, rho[i] + rng.integers(-dev2_int, dev2_int + 1))
    for i in range(I):
        if dev1_int > 0:
            eps[i] = eps[i] + rng.integers(-dev1_int, dev1_int + 1)
        # deadline leaves room for the SLOWEST in-house option of job i
        # (otherwise the job is outsource-only by construction)
        eps[i] = max(eps[i], rho[i] + min_window[i])
    return rho.astype(int), eps.astype(int)


# ---------- Cost layer ----------
def make_costs(tau_matrix, cost_mode, gamma, gamma_scale, rng,
               flat_lo=2, flat_hi=7):
    """tau_matrix: I x m. Returns integer cost matrix I x m."""
    if cost_mode == "rate":
        cost = np.rint(tau_matrix * np.asarray(gamma)[None, :])
    elif cost_mode == "gap_d":
        p_max = tau_matrix.max()
        noise = rng.integers(-2, 3, size=tau_matrix.shape)
        cost = np.rint(gamma_scale * (p_max + 1 - tau_matrix) + noise)
    elif cost_mode == "flat":
        cost = rng.integers(flat_lo, flat_hi + 1, size=tau_matrix.shape)
    else:
        raise ValueError(f"Unknown cost_mode {cost_mode}")
    return np.maximum(cost.astype(int), 1)


def make_out_cost(cost, out_mode, alpha_out, e_const):
    """Returns the integer outsourcing-cost vector e (length I)."""
    if out_mode == "alpha":
        return np.rint(alpha_out * cost.max(axis=1)).astype(int)
    if out_mode == "const":
        return np.full(cost.shape[0], int(e_const), dtype=int)
    raise ValueError(f"Unknown out_mode {out_mode}")


def default_gamma(scenario, tau_cols_mean, gamma_old=3.0,
                  s1_ratio=0.5, s2_premium=1.3):
    """
    S1: gamma_new = s1_ratio * gamma_old (new cheaper at equal speed).
    S2: gamma_new = s2_premium * gamma_old * (mean p_old / mean p_new)
        so that catalog-mean cost is approximately s2_premium times the old.
    Generalizes to m > 2 by treating machine 1 as old and scaling the rest.
    """
    m = len(tau_cols_mean)
    gamma = [gamma_old] * m
    for k in range(1, m):
        if scenario == "S1":
            gamma[k] = s1_ratio * gamma_old
        else:  # S2
            speed_ratio = tau_cols_mean[0] / max(tau_cols_mean[k], 1e-9)
            gamma[k] = s2_premium * gamma_old * speed_ratio
    return gamma


# ---------- Catalog loading ----------
def load_catalog(products_csv):
    """Returns (tau_catalog I_cat x m, proc_cols, column means).
    Same column-detection logic as PMS_instances_newdef."""
    products_df = pd.read_csv(products_csv)
    proc_cols = [c for c in products_df.columns
                 if c.startswith("processing_time") or c in ["processing",
                                                             "processing_time"]]
    if len(proc_cols) == 0:
        raise ValueError(f"No processing-time columns found in {products_csv}!")
    tau_catalog = products_df[proc_cols].to_numpy(dtype=int)
    cat_means = [float(products_df[c].mean()) for c in proc_cols]
    return tau_catalog, proc_cols, cat_means


def resolve_gamma(scenario, cat_means, cost_mode, gamma,
                  gamma_old, s1_ratio, s2_premium):
    if gamma is None and cost_mode == "rate":
        gamma = default_gamma(scenario, cat_means, gamma_old,
                              s1_ratio, s2_premium)
    return gamma


# ---------- Main generation ----------
def make_instance(tau_catalog, seed, scenario, I, theta_type, tightness,
                  cost_mode="rate", gamma=None, gamma_scale=1.0,
                  alpha_out=2.0, out_mode="alpha", e_const=10,
                  flat_lo=2, flat_hi=7,
                  sigma_factor=0.6, dev_factor=0.15,
                  load=None, jitter_frac=0.25):
    """Build ONE instance from seed, catalog, and configuration. Returns a dict with the
    CSV row payload (list-valued fields) plus its own seed."""
    theta_type = THETA_ALIAS.get(theta_type, theta_type)
    rng = np.random.default_rng(seed)
    m = tau_catalog.shape[1]

    # --- Sample jobs from the catalog (uniform with replacement) ---
    picks = rng.integers(0, tau_catalog.shape[0], size=I)
    tau_matrix = tau_catalog[picks, :]

    cost = make_costs(tau_matrix, cost_mode, gamma, gamma_scale, rng,
                      flat_lo, flat_hi)
    out_cost = make_out_cost(cost, out_mode, alpha_out, e_const)

    # --- Geometry ---
    tau_avg_overall = float(tau_matrix.mean(axis=1).mean())
    opt_work = float(tau_matrix.min(axis=1).sum())   # sum_i min_j tau_ij
    if load is None:
        # LEGACY path: sigma scales with the catalog MEAN time; `tightness`
        # rescales it. The realised load then depends on the catalog through
        # mean_i(min_j tau_ij) / mean_ij(tau_ij), which drifts with m -- at a
        # shared tightness the m=5 cells sit ~13% looser than the m=2 cells.
        base_scale = tau_avg_overall * I / m
        sigma = sigma_factor * base_scale * tightness
        dev1 = dev_factor * base_scale * tightness
        dev2 = dev_factor * base_scale * tightness
    else:
        # LOAD-TARGETED path. The binding capacity is NOT m*sigma: deadline
        # jitter pushes the latest deadline out to ~sigma*(1+jitter_frac), and
        # that horizon is what machines can actually fill. So we target
        #
        #     L = sum_i min_j tau_ij / ( m * (max_i eps_i - min_i rho_i) )
        #
        # the exact prefix-capacity ratio at the last deadline. L > 1 is then a
        # CERTIFICATE that some jobs cannot be finished in-house on time: at
        # least a fraction (1 - 1/L) of the optimistic work must be outsourced,
        # whatever the schedule and whatever the cost basis. L is invariant in
        # n, in m and in the catalog.
        sigma = opt_work / (m * load * (1.0 + jitter_frac))
        dev1 = jitter_frac * sigma
        dev2 = jitter_frac * sigma

    theta_min = np.arctan(1.0 / tau_avg_overall)
    theta = {"min": theta_min,
             "mid": theta_min + (np.pi / 2 - theta_min) * 0.3,
             "max": np.pi / 2}[theta_type]

    rho_p, eps_p = generate_perfect_parallelogram(I, theta, sigma)
    min_window = tau_matrix.max(axis=1)
    rho, eps = add_fluctuations(rho_p, eps_p, I, dev1, dev2, min_window, rng)

    entry = {"I": I, "rho": rho.tolist(), "eps": eps.tolist()}
    for k in range(m):
        entry[f"tau_m{k+1}"] = tau_matrix[:, k].tolist()
    for k in range(m):
        entry[f"cost_m{k+1}"] = cost[:, k].tolist()
    entry["out_cost"] = out_cost.tolist()
    entry["sigma"] = int(round(sigma))
    entry["opt_work"] = int(opt_work)
    entry["horizon"] = int(eps.max() - rho.min())
    # realised prefix-capacity ratio at the last deadline (see above)
    entry["load_eff"] = round(opt_work / (m * (eps.max() - rho.min())), 6)
    entry["seed"] = int(seed)
    return entry


def instance_seeds(base_seed, num_instances):
    """Well-separated per-instance seeds; each recorded in the CSV."""
    return [int(s) for s in
            np.random.SeedSequence(base_seed).generate_state(num_instances)]


def generate_instances(products_csv, scenario, num_instances=10, I=30,
                       theta_type="mid", tightness=1.0,
                       cost_mode="rate", gamma=None,
                       gamma_old=3.0, s1_ratio=0.5, s2_premium=1.3,
                       gamma_scale=1.0, alpha_out=2.0,
                       out_mode="alpha", e_const=10,
                       flat_lo=2, flat_hi=7,
                       sigma_factor=0.6, dev_factor=0.15,
                       load=None, jitter_frac=0.25,
                       base_seed=0, verbose=False):
    """In-memory instance list (no disk I/O). Returns (rows, gamma)."""
    tau_catalog, proc_cols, cat_means = load_catalog(products_csv)
    gamma = resolve_gamma(scenario, cat_means, cost_mode, gamma,
                          gamma_old, s1_ratio, s2_premium)
    if verbose:
        print(f"Catalog {products_csv}: {tau_catalog.shape[0]} products, "
              f"{tau_catalog.shape[1]} machines ({proc_cols})")
        if gamma is not None:
            print(f"gamma (cost rates, M1=old): {[round(g, 3) for g in gamma]}")

    rows = [make_instance(tau_catalog, sd, scenario, I, theta_type, tightness,
                          cost_mode=cost_mode, gamma=gamma,
                          gamma_scale=gamma_scale, alpha_out=alpha_out,
                          out_mode=out_mode, e_const=e_const,
                          flat_lo=flat_lo, flat_hi=flat_hi,
                          sigma_factor=sigma_factor, dev_factor=dev_factor,
                          load=load, jitter_frac=jitter_frac)
            for sd in instance_seeds(base_seed, num_instances)]
    return rows, gamma


def generate(products_csv,
             scenario,                  # "S1" | "S2" (must match the catalog)
             num_instances=10,
             I=30,
             theta_type="mid",          # "A"/"max" | "C"/"mid" | "B"/"min"
                                        # (FOCAPO/IJOC taxonomy: A simultaneous
                                        # release, B fully staggered, C partial)
             tightness=1.0,             # scales sigma; < 1 = tighter deadlines
             sigma_factor=0.6,
             dev_factor=0.15,
             cost_mode="rate",
             gamma=None,                # explicit rates; None -> scenario default
             gamma_old=3.0, s1_ratio=0.5, s2_premium=1.3,
             gamma_scale=1.0,           # gap_d only
             alpha_out=2.0,
             out_mode="alpha", e_const=10,
             flat_lo=2, flat_hi=7,
             load=None,                 # target nominal load; overrides tightness
             jitter_frac=0.25,          # dev1/dev2 as a fraction of sigma
             seed=0,
             out_name=None):
    rows, _ = generate_instances(
        products_csv, scenario, num_instances, I, theta_type, tightness,
        cost_mode, gamma, gamma_old, s1_ratio, s2_premium, gamma_scale,
        alpha_out, out_mode, e_const, flat_lo, flat_hi,
        sigma_factor, dev_factor, load=load, jitter_frac=jitter_frac,
        base_seed=seed, verbose=True)

    df = pd.DataFrame(rows)
    m = len([c for c in df.columns if c.startswith("tau_m")])
    df.insert(0, "scenario", scenario)
    df.insert(1, "theta_type", THETA_ALIAS.get(theta_type, theta_type))
    df.insert(2, "tightness", tightness if load is None else np.nan)
    df.insert(3, "load", load if load is not None else np.nan)
    df.insert(4, "cost_mode", cost_mode)
    if out_name is None:
        knob = (f"tight{tightness}" if load is None else f"load{load}")
        out_name = (f"Cost_instances_{m}m_{I}_{scenario}_{theta_type}"
                    f"_{knob}_alpha{alpha_out}_{cost_mode}.csv")
    df.to_csv(out_name, index=False)
    print(f"Saved {len(rows)} {scenario} instances to {out_name}")
    return out_name


if __name__ == "__main__":
    # S1 = identical catalog (new machine same speed, cheaper to run)
    generate("products_2m_identical.csv", scenario="S1",
             num_instances=5, I=15, tightness=0.6, seed=1,
             out_name="Cost_instances_2m_15_S1_smoke.csv")
    # S2 = UNRELATED catalog (job-dependent speedups incl. reversals; headline)
    # (products_2m_related.csv = uniform ~1.9x speedup, Q-like intermediate family)
    generate("products_2m_unrelated.csv", scenario="S2",
             num_instances=5, I=15, tightness=0.55, seed=2,
             out_name="Cost_instances_2m_15_S2_smoke.csv")
