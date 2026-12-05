# DONUT-NLL smoothness progress

Updated 2026-12-04. Branch `Andrew_Smoothness`, starting at `f5281a2` with a clean worktree.

## Initial audit

- The branch already adds `lambda_smooth`, a predictor loss, a local diagnostic test and a Killarney smoke script. Original training enters through `train_donut_nll.py` and `predictors/donut_nll.py`. Sampling enters through `sample_donut_nll.py`, and Waymo policy scoring uses the separate TraDiE-policies repository.
- The two committed `csv_logs/donut-smoke-test/version_{0,1}/hparams.yaml` files record `lambda_smooth: 0.05`, one device and effective batch size 64. They contain configurations only. The 500-step, four-GPU smoke script records a requested budget. No paired metrics, completed smoothness logs or checkpoint files are tracked. The reported runs at 20, 50, 100 and 500 steps and checks at weights 0 and 1 are unverified.
- The local `origin/main` snapshot at `7b13ee3` adds `CLUSTER_RUNBOOK.md`, `EXPERIMENTS.md` and a team README. The log records evaluation of the released 228,300-step model on 44,097 validation scenes, and other baseline retrains with different budgets. They provide historical context for the proposed comparison. No matched 500-step reference is documented there. The multi-agent branch adds separate joint-prediction scripts that use the released model and external policy outputs.
- This Windows checkout has Python 3.13, CPU PyTorch and NumPy. Lightning, PyG and GPU support are unavailable. The local checkout and known sibling checkout have no processed Waymo train/val directories or released checkpoint at their expected paths. No authenticated Killarney SSH session is available. The runbook's `ssh -O check killarney.alliancecan.ca` returned `No ControlPath specified`. The cluster job and checkpoint status remains unverified.
- A read-only GitHub check confirmed `origin/main` is still `7b13ee3` and the published individual branch is still `f5281a2`. The remote multi-agent branch advanced beyond the local snapshot. Main's changes since the merge base concern repository docs, with no file overlap with the smoothness changes.

## Work in progress

- [x] Fix validity-window masking and remove double-shifting of auxiliary trajectory means. Verify exact zero-weight loss parity locally for all three loss types with and without `target_loss_only`. Local tests also cover gradients and loss weighting. Actual distributed checkpoint execution requires Killarney.
- [x] Add seeded starts, optional shared initialization with fresh optimizers, periodic checkpointing and final `last.ckpt`. Validation records the actual loaded optimizer step.
- [x] Align `WaymoTransform` with PyG's `forward` signature, which the team cluster runbook identifies as required with PyG 2.7 and is also supported in the pinned PyG 2.6.1.
- [x] Add native validation acceleration, jerk, minADE/minFDE and exports for the team's Waymo-style scorer.
- [x] Prepare matched `lambda_smooth=0` and `0.05` Killarney jobs and exact commands in [SMOOTHNESS_EXPERIMENT.md](SMOOTHNESS_EXPERIMENT.md).
- [x] Run feasible local verification. `python -X utf8 test_smooth_loss.py` passed all 6 standalone checks and skipped Lightning integration. Tensor checks on the actual objective passed parity, invalid-window, gradient and auxiliary alignment cases. Python compilation, Bash syntax, mocked Slurm argument dispatch, an analytic acceleration/jerk test and synthetic sampling/export passed. The paired comparison test verified CSV/JSON deltas, scorer dispatch, overlap-context preservation and mismatched-coverage rejection.
- [x] Save the protocol, pending JSON and the LaTeX equations, table and draft paragraphs. Section B integration, true distributed training, checkpoint loading on Killarney and validation scoring remain unverified with real data.
- [x] Check ignore rules for datasets, checkpoints, run artifacts, environments and credentials. Existing tracked hparams remain historical evidence. GitHub main's changes and the individual contribution have disjoint file paths.
- [ ] Stage, commit and push the reviewed source/documentation files by December 5.
- [ ] Run the matched training and validation arrays from an authenticated Killarney session. Record job IDs, actual steps and elapsed time here. Score both completed exports, then add measured CSV/JSON and report results.

## Experiment status

The shortest matched comparison is two runs with the same Waymo data, seed, model and checkpoint step, followed by identical validation settings. The documented starting configuration is 500 optimizer steps from scratch, effective batch 64, seed 0, four H100s per training arm and 1,000 common validation scenes. Both arms can use the same trusted initial weights if recorded as fine-tuning. The optional local TraDiE scorer revision is `74493c38338efe37491c95d073334169d0521216`. The comparison CLI matches recorded training settings, optimizer steps and validation coverage, and writes `comparison.json` and `comparison.csv` in the validation directory. No cluster jobs or measured Waymo results are available. Update [SMOOTHNESS_RESULTS.json](SMOOTHNESS_RESULTS.json), the [experiment summary](SMOOTHNESS_EXPERIMENT.md) and the [Prism draft](SMOOTHNESS_REPORT.tex) with actual measurements after both arms finish.

### Resume commands on Killarney

Use the scratch checkout and environment variables in [the runbook](SMOOTHNESS_EXPERIMENT.md#reproduce-on-killarney). A fresh `smoothness-pair-v2-*` name labels the Slurm jobs and output directory under `$HOME/scratch/DONUT-NLL-smoothness-v2-results`. The runbook also covers checking for existing checkpoints, a 32-scene inference smoke test, ground-truth scoring, full validation and recovery.

```bash
OUTPUT_ROOT="$HOME/scratch/DONUT-NLL-smoothness-v2-results"
mkdir -p "$OUTPUT_ROOT"
RUN_DIR=$(mktemp -d "$OUTPUT_ROOT/smoothness-pair-v2-$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
RUN_NAME=${RUN_DIR##*/}
mkdir -p "$RUN_DIR/logs"
train=$(sbatch --parsable --job-name="${RUN_NAME}-train" --account="$ACCOUNT" --gpus-per-node=h100:4 --ntasks-per-node=4 --mem=128G --output="$RUN_DIR/logs/train-%A_%a.out" slurm/smoothness_train.sh "$DATA_ROOT" "$RUN_DIR" 500)
val=$(sbatch --parsable --job-name="${RUN_NAME}-val" --account="$ACCOUNT" --gpus-per-node=h100:1 --mem=64G --dependency="afterok:${train%%;*}" --output="$RUN_DIR/logs/val-%A_%a.out" slurm/smoothness_validate.sh "$DATA_ROOT" "$RUN_DIR" 1000)
printf 'Train %s\nValidation %s\nOutput %s\n' "$train" "$val" "$RUN_DIR"
sacct -X -j "${train%%;*},${val%%;*}" --format=JobID,State,Elapsed,ExitCode
# After both validation tasks complete:
"$PYTHON_BIN" compare_smoothness.py "$RUN_DIR/validation" --expected_steps 500
```

## GitHub handoff

Run from the repository root after reviewing `git status` and the diff.

```text
git add -- .gitattributes .gitignore predictors/donut_nll.py train_donut_nll.py test_smooth_loss.py transforms/waymo_transform.py sample_donut_nll.py waymo_validation_metrics.py compare_smoothness.py slurm/smoothness_train.sh slurm/smoothness_validate.sh slurm/smoothness_score.sh SMOOTHNESS_PROGRESS.md SMOOTHNESS_EXPERIMENT.md SMOOTHNESS_RESULTS.json SMOOTHNESS_REPORT.tex
git diff --cached --check
git commit -m "Finish DONUT-NLL smoothness validation pipeline"
git push origin Andrew_Smoothness
```
