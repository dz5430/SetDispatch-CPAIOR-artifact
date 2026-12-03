"""Solver-free baselines for unrelated PMS with hard deadlines and outsourcing.

Minimize sum(c_ij for kept jobs) + sum(e_i for outsourced jobs). Integer release
times, processing times and deadlines; nonpreemptive jobs; no setup times/costs.
This is an adaptation of insertion, variable-neighborhood descent and iterated
greedy, NOT a reproduction of a published algorithm. See HEURISTIC_BASELINES.md.

Only NumPy (through the shared validator) and the standard library are required.
External convention: alloc=1..m, 0=outsourced; starts=-1 for outsourced jobs.
The solver never reads reference objectives, expert allocations or ML labels.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from pms_cost_validation import validate_inputs, validate_solution


RULES = ("edd", "savings", "density", "regret")
METHODS = RULES + ("multistart", "vnd", "iterated_greedy")
VERSION = "cost-heuristics-v1"


@dataclass
class Problem:
    r: list
    d: list
    p: list
    c: list
    e: list

    @classmethod
    def from_arrays(cls, rho, eps, tau_im, cost_im, out_cost):
        return cls(*(a.tolist() for a in validate_inputs(
            rho, eps, tau_im, cost_im, out_cost)))

    @property
    def n(self):
        return len(self.r)

    @property
    def m(self):
        return len(self.p[0])

    def saving(self, i, j):
        return self.e[i] - self.c[i][j]


class Budget:
    """Cooperative wall limit including validation and initial construction."""
    def __init__(self, start, seconds):
        self.end = math.inf if seconds is None else start + seconds
        self.expired = False

    def done(self):
        self.expired = self.expired or time.perf_counter() >= self.end
        return self.expired


def _copy(seqs):
    return [s.copy() for s in seqs]


def _profile(problem, j, seq):
    """Earliest prefix finishes and latest suffix starts for a fixed sequence.

    Inserting i at position k is feasible iff its earliest completion <= d_i
    and <= latest[k] (when a suffix exists). Release times of suffix jobs are
    respected because the starting sequence is feasible and latest >= release.
    """
    prefix = [0]
    starts = []
    for i in seq:
        s = max(prefix[-1], problem.r[i])
        f = s + problem.p[i][j]
        if f > problem.d[i]:
            return None
        starts.append(s)
        prefix.append(f)
    latest = [0] * len(seq)
    successor = math.inf
    for k in range(len(seq) - 1, -1, -1):
        i = seq[k]
        successor = min(problem.d[i], successor) - problem.p[i][j]
        latest[k] = successor
    return prefix, starts, latest


def _place(problem, j, seq, i, profile=None):
    """Best feasible insertion on one machine; (delay, finish, position)."""
    profile = _profile(problem, j, seq) if profile is None else profile
    if profile is None:
        return None
    prefix, starts, latest = profile
    best = None
    for k, t in enumerate(prefix):
        finish = max(t, problem.r[i]) + problem.p[i][j]
        if finish > problem.d[i] or (k < len(seq) and finish > latest[k]):
            continue
        delay = max(0, finish - starts[k]) if k < len(seq) else finish - t
        candidate = (delay, finish, k)
        if best is None or candidate < best:
            best = candidate
    return best


def _saving(problem, seqs):
    return sum(problem.saving(i, j) for j, seq in enumerate(seqs) for i in seq)


def _construct(problem, seqs, rule, budget, rng=None, rcl=1):
    """Insert profitable jobs; rcl>1 randomizes among the best rcl candidates.

    EDD/savings/regret choose a cheapest feasible machine for each candidate;
    density chooses its best feasible saving/processing-time pair. Regret is
    best minus second-best MACHINE saving, with outsourcing as the zero option.
    """
    seqs = _copy(seqs)
    remaining = set(range(problem.n)) - {i for s in seqs for i in s}
    while remaining and not budget.done():
        profiles = [_profile(problem, j, s) for j, s in enumerate(seqs)]
        candidates = []
        for i in sorted(remaining):
            if budget.done():
                return seqs
            options = []
            for j, seq in enumerate(seqs):
                saving = problem.saving(i, j)
                if saving <= 0:
                    continue
                place = _place(problem, j, seq, i, profiles[j])
                if place is not None:
                    delay, finish, pos = place
                    options.append((saving, j, pos, delay, finish))
            if not options:
                continue
            def machine_key(o):
                saving, j, _, delay, finish = o
                first = -saving / problem.p[i][j] if rule == "density" else -saving
                return first, -saving, delay, finish, j, o[2]
            saving, j, pos, delay, finish = min(options, key=machine_key)
            if rule == "edd":
                key = (problem.d[i], -saving, i)
            elif rule == "savings":
                key = (-saving, problem.d[i], i)
            elif rule == "density":
                key = (-saving / problem.p[i][j], -saving, problem.d[i], i)
            else:
                alternatives = sorted([o[0] for o in options] + [0], reverse=True)
                key = (-(alternatives[0] - alternatives[1]), -saving, problem.d[i], i)
            candidates.append((key, i, j, pos))
        if not candidates:
            break
        candidates.sort()
        chosen = 0 if rng is None else rng.randrange(min(rcl, len(candidates)))
        _, i, j, pos = candidates[chosen]
        seqs[j].insert(pos, i)
        remaining.remove(i)
    return seqs


def _relocate(problem, seqs, budget):
    """First strictly improving reassignment of one kept job."""
    for j, seq in enumerate(seqs):
        for pos, i in enumerate(seq):
            for h, other in enumerate(seqs):
                if budget.done():
                    return None
                if h == j or problem.c[i][h] >= problem.c[i][j]:
                    continue
                place = _place(problem, h, other, i)
                if place is not None:
                    candidate = _copy(seqs)
                    candidate[j].pop(pos)
                    candidate[h].insert(place[2], i)
                    return candidate
    return None


def _exchange_kept_out(problem, seqs, budget):
    """Replace one kept job by a more profitable outsourced job.

    The new job may use any machine/position after removing the old job.
    This explicitly searches which jobs to keep, unlike a grow-only check.
    """
    outside = sorted(set(range(problem.n)) - {i for s in seqs for i in s})
    for j, seq in enumerate(seqs):
        for pos, old in enumerate(seq):
            removed_saving = problem.saving(old, j)
            candidate = _copy(seqs)
            candidate[j].pop(pos)
            profiles = [_profile(problem, h, s) for h, s in enumerate(candidate)]
            for new in outside:
                for h, other in enumerate(candidate):
                    if budget.done():
                        return None
                    if problem.saving(new, h) <= removed_saving:
                        continue
                    place = _place(problem, h, other, new, profiles[h])
                    if place is not None:
                        candidate[h].insert(place[2], new)
                        return candidate
    return None


def _swap_machines(problem, seqs, budget):
    """Swap the positions of two kept jobs on different machines."""
    for j, seq in enumerate(seqs):
        for h in range(j + 1, problem.m):
            for pos, i in enumerate(seq):
                for other_pos, k in enumerate(seqs[h]):
                    if budget.done():
                        return None
                    if problem.c[i][h] + problem.c[k][j] >= problem.c[i][j] + problem.c[k][h]:
                        continue
                    a, b = seq.copy(), seqs[h].copy()
                    a[pos], b[other_pos] = k, i
                    if _profile(problem, j, a) is not None and _profile(problem, h, b) is not None:
                        candidate = _copy(seqs)
                        candidate[j], candidate[h] = a, b
                        return candidate
    return None


def _descent(problem, seqs, budget, stats):
    """Refill, relocate, kept/out exchange, machine swap; restart on improvement."""
    seqs = _construct(problem, seqs, "regret", budget)
    neighborhoods = (_relocate, _exchange_kept_out, _swap_machines)
    while not budget.done():
        for move in neighborhoods:
            candidate = move(problem, seqs, budget)
            if candidate is not None:
                stats[move.__name__.lstrip("_")] += 1
                seqs = _construct(problem, candidate, "regret", budget)
                break
        else:
            return seqs
    return seqs


def _result(problem, seqs):
    alloc, starts = [0] * problem.n, [-1] * problem.n
    for j, seq in enumerate(seqs):
        end = 0
        for i in seq:
            if alloc[i]:
                raise ValueError(f"Duplicate job {i}")
            starts[i] = max(end, problem.r[i])
            end = starts[i] + problem.p[i][j]
            alloc[i] = j + 1
    metrics = validate_solution(problem.r, problem.d, problem.p, problem.c,
                                problem.e, alloc, starts)
    assert metrics["total_cost"] == sum(problem.e) - _saving(problem, seqs)
    return dict(alloc=alloc, starts=starts, verified=True, **metrics)


def improve_schedule(rho, eps, tau_im, cost_im, out_cost, alloc, starts, *, time_limit=2.0):
    """Apply the same deterministic VND to any feasible starting schedule.

    The additional clock budget includes validation and sequence extraction.
    Machine order is retained when removing idle time. Regret insertion,
    relocation, kept/outsourced exchange and cross-machine swaps may change
    assignments and the outsourced set. No reference solution enters search.
    A zero budget returns the supplied schedule exactly; inputs are not mutated.
    """
    t0 = time.perf_counter()
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
        raise ValueError("time_limit must be finite and nonnegative, or None")
    problem = Problem.from_arrays(rho, eps, tau_im, cost_im, out_cost)
    before = validate_solution(rho, eps, tau_im, cost_im, out_cost, alloc, starts)
    alloc, starts = list(map(int, alloc)), list(map(int, starts))
    budget = Budget(t0, time_limit)
    stats = dict(relocate=0, exchange_kept_out=0, swap_machines=0)
    result = dict(alloc=alloc, starts=starts, verified=True, **before)
    if not budget.done():
        seqs = [sorted((i for i in range(problem.n) if alloc[i] == j+1),
                       key=lambda i: (starts[i], i)) for j in range(problem.m)]
        candidate = _result(problem, _descent(problem, seqs, budget, stats))
        assert candidate['total_cost'] <= before['total_cost'], 'VND worsened its seed'
        result = candidate
    result.update(method='warm_start_vnd', version=VERSION, initial_cost=before['total_cost'],
                  improvement=before['total_cost']-result['total_cost'], stats=stats,
                  wall_s=time.perf_counter()-t0, time_limit_s=time_limit,
                  time_limit_reached=budget.expired)
    return result


def solve_heuristic(rho, eps, tau_im, cost_im, out_cost, *, method="iterated_greedy",
                    time_limit=2.0, seed=42, iterations=100, destroy_fraction=0.15,
                    rcl=3, temperature=0.05):
    """Return a verified feasible solution; no global optimality claim.

    time_limit=None disables the clock stop (useful for fixed-work experiments).
    Time includes input checks, construction, search and final schedule audit.
    A cooperative stop can overrun by one small operation plus the final audit.
    All-outsourced is a complete fallback even for time_limit=0. Iterated greedy
    retains the best incumbent while its current solution may accept a worse
    candidate with exp(-cost_increase / T), T=temperature*mean(out_cost).
    """
    t0 = time.perf_counter()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
        raise ValueError("time_limit must be finite and nonnegative, or None")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if not isinstance(rcl, int) or rcl < 1:
        raise ValueError("rcl must be a positive integer")
    if not math.isfinite(destroy_fraction) or not 0 < destroy_fraction <= 1:
        raise ValueError("destroy_fraction must lie in (0, 1]")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    problem = Problem.from_arrays(rho, eps, tau_im, cost_im, out_cost)
    budget, rng = Budget(t0, time_limit), random.Random(seed)
    stats = dict(relocate=0, exchange_kept_out=0, swap_machines=0,
                 constructions=0, iterations=0, accepted_worse=0)
    best = [[] for _ in range(problem.m)]
    best_value = 0
    trace = [{"wall_s": time.perf_counter() - t0, "total_cost": sum(problem.e)}]

    def consider(candidate):
        nonlocal best, best_value
        value = _saving(problem, candidate)
        if value > best_value:
            best, best_value = _copy(candidate), value
            trace.append(dict(wall_s=time.perf_counter() - t0,
                              total_cost=sum(problem.e) - value))

    for rule in ((method,) if method in RULES else RULES):
        if budget.done():
            break
        candidate = _construct(problem, [[] for _ in range(problem.m)], rule, budget)
        stats["constructions"] += 1
        consider(candidate)
    if method in ("vnd", "iterated_greedy") and not budget.done():
        consider(_descent(problem, best, budget, stats))
    if method == "iterated_greedy":
        current, value = _copy(best), best_value
        temp = temperature * sum(problem.e) / problem.n
        for _ in range(iterations):
            if budget.done():
                break
            kept = [i for s in current for i in s]
            if not kept:
                break
            count = min(len(kept), max(1, math.ceil(destroy_fraction * len(kept))))
            removed = set(rng.sample(kept, count))
            partial = [[i for i in s if i not in removed] for s in current]
            # Previously outsourced jobs compete with removed jobs for capacity.
            candidate = _construct(problem, partial, rng.choice(RULES), budget, rng, rcl)
            candidate = _descent(problem, candidate, budget, stats)
            candidate_value = _saving(problem, candidate)
            consider(candidate)
            diff = candidate_value - value
            if diff >= 0 or (temp > 0 and rng.random() < math.exp(diff / temp)):
                current, value = candidate, candidate_value
                stats["accepted_worse"] += int(diff < 0)
            stats["iterations"] += 1
    result = _result(problem, best)
    result.update(method=method, version=VERSION, seed=seed,
                  status="feasible_heuristic", proven_optimal=False,
                  wall_s=time.perf_counter() - t0, time_limit_s=time_limit,
                  time_limit_reached=budget.expired, stats=stats, trace=trace,
                  settings=dict(iterations=iterations, destroy_fraction=destroy_fraction,
                                rcl=rcl, temperature=temperature),
                  cost_ratio=(result["total_cost"] / sum(problem.e) if sum(problem.e) else None))
    return result


def parse_instance_row(row):
    """Read only problem data from existing one-instance-per-row CSVs.

    References and solution columns may be present but do not enter the solver.
    Reject setup columns instead of silently solving a different problem.
    """
    if any("setup" in str(k).lower() and str(v).strip() for k, v in row.items()):
        raise ValueError("Setup fields are unsupported by this no-setup baseline")
    tau_cols = sorted((k for k in row if re.fullmatch(r"tau_m[1-9][0-9]*", k)),
                      key=lambda k: int(k.split("_m")[1]))
    cost_cols = sorted((k for k in row if re.fullmatch(r"cost_m[1-9][0-9]*", k)),
                       key=lambda k: int(k.split("_m")[1]))
    if not tau_cols or tau_cols != [f"tau_m{j+1}" for j in range(len(tau_cols))]:
        raise ValueError("Require consecutive machine columns starting at 1")
    if cost_cols != [f"cost_m{j+1}" for j in range(len(tau_cols))]:
        raise ValueError("Processing-time and cost machine columns must match")
    def vector(k):
        value = ast.literal_eval(row[k]) if isinstance(row[k], str) else row[k]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{k} must be a vector")
        return value
    values = {k: vector(k) for k in ["rho", "eps", "out_cost"] + tau_cols + cost_cols}
    n, m = len(values["rho"]), len(tau_cols)
    if any(len(v) != n for v in values.values()):
        raise ValueError("All job vectors must have the same length")
    if "I" in row and float(row["I"]) != n:
        raise ValueError("I metadata does not match job vectors")
    if "m" in row and float(row["m"]) != m:
        raise ValueError("m metadata does not match machine columns")
    return dict(rho=values["rho"], eps=values["eps"], out_cost=values["out_cost"],
                tau_im=list(map(list, zip(*(values[k] for k in tau_cols)))),
                cost_im=list(map(list, zip(*(values[k] for k in cost_cols)))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New results CSV (never overwrites)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["iterated_greedy"])
    parser.add_argument("--time-limit", type=float, default=2.0, help="Seconds per instance/method")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--limit", type=int, help="Maximum instances across all input files")
    parser.add_argument("--ids", type=Path, help="JSON list of exact instance IDs")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    ids = json.loads(args.ids.read_text()) if args.ids else None
    if ids is not None and (not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
                            or len(set(ids)) != len(ids)):
        parser.error("--ids must contain a list of distinct instance ID strings")
    ids = None if ids is None else set(ids)
    details_path = args.output.with_suffix(args.output.suffix + ".schedules.jsonl")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    for path in (args.output, details_path, manifest_path):
        if path.exists():
            parser.error(f"Refusing to overwrite {path}")
    selected, seen = [], set()
    for path in args.input:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row_no, row in enumerate(csv.DictReader(handle)):
                ident = row.get("instance_id") or f"{path.name}:{row_no}"
                if ids is not None and ident not in ids:
                    continue
                if ident in seen:
                    raise ValueError(f"Duplicate instance ID: {ident}")
                seen.add(ident)
                selected.append((path, row_no, ident, row, parse_instance_row(row)))
                if args.limit and len(selected) >= args.limit:
                    break
        if args.limit and len(selected) >= args.limit:
            break
    if ids is not None and not args.limit and seen != ids:
        raise ValueError(f"Missing requested instance IDs: {sorted(ids-seen)}")
    if not selected:
        raise ValueError("No matching instances")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["instance_id", "source_csv", "source_row", "pair_id", "n", "m", "band",
              "release_mode", "method", "seed", "total_cost", "inhouse_cost", "outsource_cost",
              "n_outsourced", "wall_s", "verified", "status", "time_limit_reached", "iterations"]
    with args.output.open("x", newline="", encoding="utf-8") as output, \
            details_path.open("x", encoding="utf-8") as detail:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for path, row_no, ident, row, inst in selected:
            for method in args.methods:
                result = solve_heuristic(**inst, method=method, time_limit=args.time_limit,
                                         iterations=args.iterations, seed=args.seed)
                record = dict(instance_id=ident, source_csv=str(path), source_row=row_no,
                              pair_id=row.get("pair_id", ""), n=len(inst["rho"]),
                              m=len(inst["tau_im"][0]), band=row.get("pressure_band", ""),
                              release_mode=row.get("release_mode", ""),
                              iterations=result["stats"]["iterations"])
                record.update({k: result[k] for k in fields if k in result})
                writer.writerow(record)
                detail.write(json.dumps(dict(instance_id=ident, **result)) + "\n")
                output.flush()
                detail.flush()
                print(f"{ident} {method}: cost={result['total_cost']} "
                      f"outsourced={result['n_outsourced']} wall={result['wall_s']:.3f}s", flush=True)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(version=VERSION, solver_source_sha256=digest(Path(__file__)),
                    validator_sha256=digest(Path(__file__).with_name("pms_cost_validation.py")),
                    inputs={str(p): digest(p) for p in args.input}, instance_ids=[s[2] for s in selected],
                    methods=args.methods, seed=args.seed, time_limit_s=args.time_limit,
                    iterations=args.iterations, schedules=str(details_path), results_sha256=digest(args.output))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
