"""Sadykov-Wolsey-inspired costs conditioned on the frozen time catalogue.

This is an adaptation of section 4.2 of doi:10.1287/ijoc.1040.0110:
product-level fitted time effects, a frozen catalogue, and our own outsourcing
rule. It is not sampling the posterior of the original joint generator.
No scheduling outcomes or reference objectives enter the fit or random seeds.
"""
import copy
import hashlib
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

VERSION = "sw-inverse-v1"


def seed_for(key):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def payload_sha(inst):
    return hashlib.sha256(json.dumps(
        [inst[k] for k in ("rho", "eps", "tau_im", "cost_im", "out_cost")],
        separators=(",", ":")).encode()).hexdigest()


def fit_time_bases(p):
    """Minimum absolute error of unrounded centers, with exact support bounds.

    t_m,s_q are integer in [4,14]. Minimize sum |t_m+s_q-2*p_qm|.
    Enforce |floor((t_m+s_q+1)/2)-p_qm| <= 3 via integer inequalities.
    Among optima choose the lexicographically smallest (t_1,...,t_5,s_0,...).
    This explicit tie rule resolves non-identifiability without seed screening.
    """
    p = np.asarray(p, dtype=int)
    nq, nm = p.shape
    nv, ne = nq + nm, p.size
    a = np.zeros((ne, nv))
    for q in range(nq):
        for m in range(nm):
            a[q * nm + m, m] = a[q * nm + m, nm + q] = 1
    v = p.ravel()
    matrix = np.vstack([np.hstack([a, np.zeros((ne, ne))]),
                        np.hstack([a, -np.eye(ne)]),
                        np.hstack([-a, -np.eye(ne)])])
    constraints = [LinearConstraint(matrix,
        np.r_[2*v-7, np.full(2*ne, -np.inf)], np.r_[2*v+6, 2*v, -2*v])]
    lb, ub = np.r_[np.full(nv, 4.), np.zeros(ne)], np.r_[np.full(nv, 14.), np.full(ne, np.inf)]
    integer = np.r_[np.ones(nv), np.zeros(ne)]
    primary = np.r_[np.zeros(nv), np.ones(ne)]

    def solve(objective):
        result = milp(objective, integrality=integer, bounds=Bounds(lb, ub),
                      constraints=constraints, options={"mip_rel_gap": 0})
        if not result.success:
            raise ValueError("Time catalogue has no certified inverse fit: " + result.message)
        return result

    result = solve(primary)
    optimum = int(round(result.fun))
    constraints.append(LinearConstraint(primary[None, :], optimum, optimum))
    for k in range(nv):
        objective = np.zeros(nv + ne)
        objective[k] = 1
        result = solve(objective)
        lb[k] = ub[k] = round(result.x[k])
    bases = np.rint(result.x[:nv]).astype(int)
    t, s = bases[:nm], bases[nm:]
    centers = (t[None, :] + s[:, None] + 1) // 2
    assert np.max(np.abs(p - centers)) <= 3
    assert int(np.abs(t[None, :] + s[:, None] - 2*p).sum()) == optimum
    return dict(machine_time_bases=t.tolist(), product_time_bases=s.tolist(),
                fitted_time_centers=centers.tolist(), time_residuals=(p-centers).tolist(),
                fit_objective_twice_l1=optimum,
                time_rmse=float(np.sqrt(np.mean((p-centers)**2))),
                tie_rule="lexicographically smallest machine then product bases")


def make_catalog(product_ids, p, catalog_key=0):
    p = np.asarray(p, dtype=int)
    if p.shape[1] != 5:
        raise ValueError("Fit the full five-machine catalogue once, then truncate")
    fit = fit_time_bases(p)
    times = np.array(fit["machine_time_bases"] + fit["product_time_bases"])
    lower, upper = np.maximum(6, times-2), np.minimum(12, times+2)
    key = f"{VERSION}|catalog|{catalog_key}"
    rng = np.random.Generator(np.random.PCG64(seed_for(key)))
    bases = rng.integers(lower, upper+1)
    a, b = bases[:5], bases[5:]
    mu = (a[None, :] + b[:, None] + 1) // 2
    reference_quote = 2 * mu[:, :2].max(axis=1)
    # A fixed full-catalogue safeguard preserves e > c on every active subset.
    quotes = np.maximum(reference_quote, mu.max(axis=1) + 4)
    return dict(version=VERSION, catalog_key=catalog_key, seed_key=key,
        seed=seed_for(key), product_ids=list(map(int, product_ids)), processing_times=p.tolist(),
        **fit, machine_cost_bases=a.tolist(), product_cost_bases=b.tolist(),
        cost_base_lower=lower.tolist(), cost_base_upper=upper.tolist(),
        cost_centers=mu.tolist(), cost_min=(mu-3).tolist(), cost_max=(mu+3).tolist(),
        outsourcing_quotes=quotes.tolist(), unguarded_quotes=reference_quote.tolist(),
        quote_safeguard_products=np.flatnonzero(quotes != reference_quote).tolist(),
        rounding="half_up", quote_rule="max(2*max(mu_q1,mu_q2), max_all5(mu_qm)+4)",
        source_url="https://webdoc.sub.gwdg.de/ebook/serien/e/CORE/dp2003-81.pdf",
        adaptation="Constrained fitted product/machine effects; uniform compatible cost bases;"
                   " per-job assignment noise; frozen catalogue; added outsourcing."
                   " Not an inverse-posterior sample of the original generator.")


def identify_products(inst, catalog):
    p = np.asarray(inst["tau_im"], dtype=int)
    full = np.asarray(catalog["processing_times"], dtype=int)
    mapping = {tuple(row): q for q, row in enumerate(full[:, :p.shape[1]])}
    if len(mapping) != len(full):
        raise ValueError("Product identification is ambiguous on this machine subset")
    return np.array([mapping[tuple(row)] for row in p], dtype=int)


def transform(inst, pair_id, catalog):
    """Pure cost-only transform; new family IDs must be assigned by the caller."""
    result = copy.deepcopy(inst)
    q = identify_products(inst, catalog)
    n, m = np.shape(inst["tau_im"])
    rng = np.random.Generator(np.random.PCG64(seed_for(f"{VERSION}|job-costs|{pair_id}")))
    noise = rng.integers(-3, 4, size=(n, 5))
    full_cost = np.asarray(catalog["cost_centers"])[q] + noise
    result["cost_im"] = full_cost[:, :m].tolist()
    result["out_cost"] = np.asarray(catalog["outsourcing_quotes"])[q].tolist()
    assert np.all(full_cost > 0)
    assert np.all(np.asarray(result["out_cost"])[:, None] > full_cost)
    assert all(result[k] == inst[k] for k in ("rho", "eps", "tau_im"))
    return result
