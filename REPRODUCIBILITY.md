# Reproducibility

## Quality and feasibility

The evaluation populations contain 1,200 cases per job count and cost structure at 80, 100, 120, 200 and 300 jobs. Quality is the mean of the per-instance percentage differences from each instance’s 12-hour MIP incumbent. Of 12,000 references, 11,792 carry optimality proofs. A method may improve on any of the other 208 incumbents.

The replay uses CPU inference, seed 42 and the supplied checkpoints. The main paper compares three SetDispatchC variants with two heuristics. The supplement adds a matched-training control. The evaluator and archived CSVs use the identifiers below.

| Paper label | Archive identifier | Method |
| --- | --- | --- |
| INS | `H` | Best of four insertion rules |
| Base | `Baseline` | SetDispatchC trained on reference examples |
| DA | `DAgger` | SetDispatchC trained on reference and residual examples |
| DA+LI | `DAgger+LI` | Local improvement starting from the DA schedule |
| IG100 | `IG100` | Iterated greedy with 100 destroy–reconstruct–descent cycles |
| Matched Base | `Matched Baseline` | Reference examples repeated to match DA’s example and minibatch counts per epoch for each machine count |

The evaluator checks assignment and start-time feasibility, that each machine processes one job at a time, and objective values. Five methods must reproduce the frozen integer cost exactly. DA+LI uses a two-second wall-clock limit, so hardware and load can change its final feasible cost.

## Sample selection

At each job count, the quick panel contains two physical instances with both cost structures. One is the first replicate in the two-machine, loose-deadline, zero-release stratum. The other is the instance with the smallest SHA-256 of the string `v3-quick-20261203|` followed by its ID in the secondary stratum below.

| Jobs | Machines | Deadline band | Release pattern |
| ---: | ---: | --- | --- |
| 80 | 3 | Tight | Staggered |
| 100 | 4 | Medium | Staggered |
| 120 | 5 | Tight | Zero |
| 200 | 3 | Medium | Zero |
| 300 | 5 | Tight | Staggered |

The recorded verification covered 120 feasible schedules and reproduced all 120 objective values. Ten cases reused completed replay schedules, which were revalidated, and ten cases were solved for this panel. The full archive reconstruction checked 72,000 saved schedules and 96,000 decomposition comparisons. Timing measurements in the release are from the original experiments.

## Additional runs

```bash
python scripts/evaluate.py --regime old --size 300 --out rerun-old300
python scripts/evaluate.py --regime new --size 300 --out rerun-new300
python scripts/solve_reference.py --regime old --size 80 --limit 1 --time-limit 60 --out rerun-mip
```

The optional reference solver requires the dependencies in `requirements-solver.txt` and an available solver license. The published reference values are retained in the per-instance tables. The evaluation archive provides inputs and trained checkpoints for inference. Exact retraining also requires the original expert labels, residual-state label caches, and historical split and selection files.

The ten further construction heuristics of the supplement (Table S2) were evaluated on 10,080 cases, including 240 of the 1,200 cases at 300 jobs per cost structure. The six-method evaluation benchmark covers all 12,000 cases.
