# -*- coding: utf-8 -*-
"""
Solver-free bounds on the MINIMUM outsourced count for hard-deadline PMS.

capacity_lb is a lower bound obtained from optimistic deadline-prefix workload.
greedy_max_inhouse constructs a feasible EDD list schedule; its outsourced count
is an upper bound on the minimum count. Thus k_min lies between these bounds.

The cost objective is different: its optimal schedule can outsource more than
k_min. The greedy count does NOT upper-bound cost-optimal outsourcing. Use a
separate minimum-count solve for physical-pressure calibration and a cost solve
for the original economic objective.
"""
import math
import numpy as np


def capacity_lb(rho, eps, tau):
    """Cheap deadline-prefix lower bound on the number of outsourced jobs."""
    n = len(rho)
    tau = np.asarray(tau)
    pmin = tau.min(axis=1)                      # optimistic work per job
    m = tau.shape[1]
    order = np.argsort(eps)
    best = 0
    for cut in range(1, n + 1):
        idx = order[:cut]
        D = eps[order[cut - 1]]
        rmin = min(rho[i] for i in idx)
        avail = m * max(0, D - rmin)
        work = pmin[idx].sum()
        if work > avail:
            # EXACT minimum removals for this prefix: greedily drop the jobs
            # that free the most optimistic work.
            excess = work - avail
            k = int(np.searchsorted(np.cumsum(np.sort(pmin[idx])[::-1]),
                                    excess, side="left") + 1)
            best = max(best, k)
    return int(best)


def greedy_max_inhouse(rho, eps, tau):
    """Fast EDD list-schedule upper bound on the minimum outsourced count.

    Jobs in earliest-deadline order; each goes to the machine that completes it
    earliest among those that can still meet its deadline, else it is
    outsourced. Valid schedule, so the count it returns is a true upper bound.
    Returns (n_outsourced, assign) with assign[i] = machine index or -1.
    """
    tau = np.asarray(tau, dtype=int)
    n, m = tau.shape
    free = np.zeros(m, dtype=int)
    assign = np.full(n, -1, dtype=int)
    order = sorted(range(n), key=lambda i: (eps[i], tau[i].min()))
    out = 0
    for i in order:
        best_j, best_fin = -1, None
        for j in range(m):
            fin = max(int(free[j]), int(rho[i])) + int(tau[i, j])
            if fin <= int(eps[i]) and (best_fin is None or fin < best_fin):
                best_j, best_fin = j, fin
        if best_j < 0:
            out += 1
        else:
            assign[i] = best_j
            free[best_j] = best_fin
    return out, assign
