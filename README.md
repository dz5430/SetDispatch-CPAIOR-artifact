# SetDispatch-CPAIOR

Code and data for *Learning to Dispatch and Outsource for Cost Minimization on Unrelated Parallel Machines*, by Daniel Zhu and Christos T. Maravelias.

SetDispatch learns when to assign a job to a machine and when to outsource it. The benchmark contains 6,000 physical instances evaluated under both machine-rate and Sadykov–Wolsey-inspired costs. Jobs have release times, hard deadlines and machine-dependent processing times and assignment costs.

## Contents

| Directory | Contents |
| --- | --- |
| `src/` | Scheduling environment, policy, decoder, heuristics, training and solver code |
| `data/` | Instance-generation catalogues and the installed benchmark |
| `models/` | Six trained policies installed from the release archive |
| `results/` | Schedule-quality summaries, reference proof counts, and paper measurements |
| `scripts/` | Artifact verification, table reconstruction, schedule evaluation and tests |
| `docs/` | Input and model fingerprints, evaluation environment and quick-panel results |

## Setup

The reference environment uses Python 3.12. From the repository root:

```bash
python -m pip install -r requirements.txt
```

Download [the v0.1 artifacts](https://github.com/dz5430/SetDispatch-CPAIOR-artifact/releases/download/v0.1/SetDispatch-CPAIOR-v0.1-artifacts.zip) to the repository root, then run:

```bash
python scripts/install_artifacts.py SetDispatch-CPAIOR-v0.1-artifacts.zip
```

The installer checks the archive and its members against SHA-256 fingerprints, then verifies the benchmark inputs and their pairing across cost structures.

## Reproduce the results

```bash
python scripts/reproduce_results.py --out reproduced
python scripts/check_paper_v3.py
python scripts/evaluate.py --quick --out rerun-quick
```

The first two commands reconstruct 60 quality groups and 40 control groups and check the paper’s 90 quality and 24 decomposition cells. The quick replay evaluates six methods on 20 cases covering all five job sizes, both cost structures, two through five machines, all three deadline bands and both release modes. The [recorded panel results](docs/quick_replay_costs.csv) give the frozen and replayed objective for each method and case.

For a full six-method replay on all 12,000 cases, omit `--quick`. Evaluation settings, numerical tolerances, and the scope of training and timing reproduction are described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Code checks

```bash
python scripts/check_code.py
```
