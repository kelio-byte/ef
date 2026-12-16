# EFretro

Choose methods and implementation to suit the research goal. Keep experiment-specific settings in the run documentation.

## GPU and artifacts

- Keep exactly one `alive` on each idle GPU. Before GPU work, ensure automatic restoration on success or failure via the [shared guard and locks](training_runs/alive_maintenance/README.md). Do not disturb other GPUs.
- Store runtimes, checkpoints, `tensorboard/` and full evaluations (`test_step<step>/`) under `training_runs/<run_id>/`. Keep analysis and reproducibility evidence in the experiment workspace. Run temporary checks in system temp directories and clean up.
- Preserve original configs, source snapshots, checkpoints, sampling evidence and metrics. Record relocations and backfills separately.

## Training

- Default to a linear scheduler unless explicitly requested otherwise. Match sampling to the training scheduler.
- Validate fully after optimizer update 1, then every 10K updates by default. Restore training RNG state. Log `val_loss` and selection metrics (including CEMR when applicable) to TensorBoard and `validation_history.jsonl`.
- Select learning rates and checkpoints on training/validation evidence only. Never tune on test results. Record and inspect loss curves, selection metrics, learning rates and gradient stability. Compare rates under controlled conditions when uncertain.
- Do not claim convergence from training loss or budget alone. If validation is still improving, report it and investigate longer training.

## Evaluation

- Use the current scorer even for frozen inference. Require `metrics_version=2` and both view-support and raw-frequency Top-k before declaring completion.
- Report counts and denominators for both Top-k rankings, correct candidate and view rates, Oracle-any and Invalid. Count all raw slots (20 views x 9 samples = 180), retaining duplicates and invalid slots in the candidate denominator.
