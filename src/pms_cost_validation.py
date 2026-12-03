"""Strict input and schedule validation shared by local and cluster solvers."""
import math
import numpy as np


def integer_array(value, name, shape=None, minimum=0):
    a = np.asarray(value)
    try:
        f = a.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite integers") from exc
    if (shape is not None and f.shape != shape) or not np.all(np.isfinite(f)):
        raise ValueError(f"Invalid shape or nonfinite values in {name}")
    if np.any(f != np.rint(f)) or np.any(f < minimum):
        raise ValueError(f"{name} must contain integers >= {minimum}")
    return f.astype(np.int64)


def validate_inputs(rho, eps, tau, cost, out_cost):
    p = integer_array(tau, "processing times", minimum=1)
    if p.ndim != 2 or min(p.shape) < 1:
        raise ValueError("Require at least one job and one machine")
    n, m = p.shape
    r = integer_array(rho, "releases", (n,))
    d = integer_array(eps, "deadlines", (n,))
    c = integer_array(cost, "in-house costs", (n, m))
    e = integer_array(out_cost, "outsourcing costs", (n,))
    # Empty individual start windows are allowed: those jobs can be outsourced.
    return r, d, p, c, e


def validate_solution(rho, eps, tau, cost, out_cost, alloc, starts):
    r, d, p, c, e = validate_inputs(rho, eps, tau, cost, out_cost)
    n, m = p.shape
    a = integer_array(alloc, "allocations", (n,))
    s = integer_array(starts, "start times", (n,), minimum=-1)
    if np.any(a > m) or np.any(s[a == 0] != -1):
        raise ValueError("Invalid machine or outsourced-job start time")
    in_cost = out_cost_value = 0
    for i in range(n):
        if a[i] == 0:
            out_cost_value += int(e[i])
        else:
            j = a[i] - 1
            if s[i] < r[i] or s[i] + p[i, j] > d[i]:
                raise ValueError(f"Job {i} violates its release/deadline window")
            in_cost += int(c[i, j])
    for j in range(m):
        end = 0
        for i in sorted(np.flatnonzero(a == j + 1), key=lambda i: (s[i], i)):
            if s[i] < end:
                raise ValueError(f"Jobs overlap on machine {j + 1}")
            end = int(s[i] + p[i, j])
    return dict(total_cost=in_cost + out_cost_value, inhouse_cost=in_cost,
                outsource_cost=out_cost_value, n_outsourced=int(np.sum(a == 0)))


def integer_lower_bound(value, fallback=0):
    if value is None or not math.isfinite(float(value)):
        return int(fallback)
    return max(int(fallback), math.ceil(float(value) - 1e-5))
