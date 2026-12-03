# SetDispatchC checkpoints

Each cost structure has three checkpoints. **Base** is trained on reference examples extracted from optimal schedules. **DA** is trained from scratch on reference and residual examples. **Matched Base**, the supplemental control, repeats reference examples to match DA’s training volume. **DA+LI** uses the DA checkpoint and applies local improvement after schedule construction.

The [artifact manifest](../docs/evaluation_artifact_manifest.json) lists all six checkpoint files and their SHA-256 hashes.
