# DONUT-NLL smoothness progress

Updated 2026-12-04. Branch `Andrew_Smoothness`, starting at `f5281a2` with a clean worktree.

## Initial audit

- The branch already adds `lambda_smooth`, a predictor loss, a local diagnostic test and a Killarney smoke script. Original training enters through `train_donut_nll.py` and `predictors/donut_nll.py`. Sampling enters through `sample_donut_nll.py`, and Waymo policy scoring uses the separate TraDiE-policies repository.
- The two committed `csv_logs/donut-smoke-test/version_{0,1}/hparams.yaml` files record `lambda_smooth: 0.05`, one device and effective batch size 64. They contain configurations only. The 500-step, four-GPU smoke script records a requested budget. No paired metrics, completed smoothness logs or checkpoint files are tracked. The reported runs at 20, 50, 100 and 500 steps and checks at weights 0 and 1 are unverified.
- The local `origin/main` snapshot at `7b13ee3` adds `CLUSTER_RUNBOOK.md`, `EXPERIMENTS.md` and a team README. The log records evaluation of the released 228,300-step model on 44,097 validation scenes, and other baseline retrains with different budgets. They provide historical context for the proposed comparison. No matched 500-step reference is documented there. The multi-agent branch adds separate joint-prediction scripts that use the released model and external policy outputs.
- This Windows checkout has Python 3.13, CPU PyTorch and NumPy. Lightning, PyG and GPU support are unavailable. The local checkout and known sibling checkout have no processed Waymo train/val directories or released checkpoint at their expected paths. The local SSH control check returned `No ControlPath specified`. The user supplied the Killarney inventory and initial queue state below.
- A read-only GitHub check confirmed `origin/main` is still `7b13ee3` and the published individual branch is still `f5281a2`. The remote multi-agent branch advanced beyond the local snapshot. Main's changes since the merge base concern repository docs, with no file overlap with the smoothness changes.

## Work in progress

- [x] Fix validity-window masking and remove double-shifting of auxiliary trajectory means. Verify exact zero-weight loss parity locally for all three loss types with and without `target_loss_only`. Local tests also cover gradients and loss weighting. Actual distributed checkpoint execution requires Killarney.
- [x] Add seeded starts, optional shared initialization with fresh optimizers, periodic checkpointing and final `last.ckpt`. Validation records the actual loaded optimizer step.
- [x] Align `WaymoTransform` with PyG's `forward` signature, which the team cluster runbook identifies as required with PyG 2.7 and is also supported in the pinned PyG 2.6.1.
- [x] Add native validation acceleration, jerk, minADE/minFDE and exports for the team's Waymo-style scorer.
- [x] Prepare matched `lambda_smooth=0` and `0.05` Killarney jobs and exact commands in [SMOOTHNESS_EXPERIMENT.md](SMOOTHNESS_EXPERIMENT.md).
- [x] Run feasible local verification. `python -X utf8 test_smooth_loss.py` passed all 6 standalone checks and skipped Lightning integration. Tensor checks on the actual objective passed parity, invalid-window, gradient and auxiliary alignment cases. Python compilation, Bash syntax, mocked Slurm argument dispatch, an analytic acceleration/jerk test and synthetic sampling/export passed. The paired comparison test verified CSV/JSON deltas, scorer dispatch, overlap-context preservation and mismatched-coverage rejection.
- [x] Save the protocol, LaTeX equations, table and draft paragraphs. The paired Killarney runs verified four-GPU training, checkpoint restoration and native validation exports. TraDiE scoring remains pending.
- [x] Check ignore rules for datasets, checkpoints, run artifacts, environments and credentials. Existing tracked hparams remain historical evidence. GitHub main's changes and the individual contribution have disjoint file paths.
- [x] Stage, commit and push the source and initial documentation. Local `Andrew_Smoothness` and `origin/Andrew_Smoothness` both showed `61695a9` before the queue update.
- [x] Submit the matched training and validation arrays from Killarney. The user supplied the job IDs and initial queue state below.
- [x] Verify both arms saved at step 500 and both native validation tasks completed. Generate paired comparison CSV and JSON on Killarney.
- [x] Record measured native validation results in the experiment summary, results JSON and Prism draft.
- [x] Prepare a `0.01` and `0.10` strength sweep and a four-weight comparison that reuses the existing exports.
- [x] Submit both sweep arms and finish native validation on Killarney. Job IDs and runtimes are recorded below.
- [x] Generate the four-weight comparison and record the measured `0.01` and `0.10` rows.
- [ ] Run TraDiE scoring for Waymo-style metrics if the validation ground truth is available.
- [ ] Push the four-weight results and report updates to `Andrew_Smoothness`.

## Experiment status

The user submitted the 500-step paired run on Killarney on December 4, 2026. The plan uses effective batch 64, seed 0, four H100s per training arm and 1,000 common validation scenes. Baseline `8522948_0` failed after 28:59 with exit code `9:0`. Rank 0 hit CUDA OOM in the refiner's social attention on a 79.18 GiB GPU while allocating another 136 MiB. The progress bar reached 2,000 microbatches, approximately 250 optimizer steps at accumulation 8. Smoothness task `8522948_1` failed after 29:00 with CUDA OOM while allocating another 406 MiB. Both arms left 104 MiB `last.ckpt` files. The restored optimizer steps still need confirmation. Validation `8522949` depends on the failed original array and needs replacement.

The user pulled recovery commit `464f1dc` on Killarney and resumed both arms with activation checkpointing. Slurm reported baseline retry `8524746_0` as `COMPLETED 0:0` after 34:47 and smoothness retry `8524878_1` as `COMPLETED 0:0` after 34:25. Both logs confirmed that `last.ckpt` was saved at optimizer step 500. Baseline validation `8526880_0` and smoothness validation `8526880_1` completed with `0:0` after 9:34 and 9:48 respectively. The comparison command accepted their matching metadata and wrote `validation/comparison.json` and `validation/comparison.csv` in the run directory. The user supplied the CSV with native minADE, minFDE, acceleration and jerk for 4,358 targets in 1,000 scenes. Exact values and deltas are in [SMOOTHNESS_RESULTS.json](SMOOTHNESS_RESULTS.json). Compared with baseline, the smoothness arm reduced mean acceleration by 32.97% and jerk by 33.42%. Both native displacement metrics improved by about 2% in this one-seed, 500-step comparison.

Added `--checkpoint_social` to the model and enabled it by default in the paired training wrapper. This follows the team runbook's memory fix and keeps model parameters, batch sizes and optimizer configuration compatible with the existing checkpoint. A CPU fixture running the decoder checkpoint branch matched outputs and gradients exactly with dropout, loaded the original state dict strictly and passed inference. Python compilation, Bash parsing and a mocked resume dispatch passed. Killarney GPU recovery remains unverified. The [recovery commands](SMOOTHNESS_EXPERIMENT.md#resume-after-the-baseline-gpu-oom) resume the baseline and attach a fresh validation array. A one-arm mid-epoch resume can change batch exposure order, so record it when interpreting the comparison.

The recovery patch was pushed as `464f1dc` using the following file set.

```text
git add -- modules/donut_net.py predictors/donut_nll.py slurm/smoothness_train.sh SMOOTHNESS_EXPERIMENT.md SMOOTHNESS_PROGRESS.md SMOOTHNESS_RESULTS.json
git diff --cached --check
git commit -m "Checkpoint social attention for Waymo training recovery"
git push origin Andrew_Smoothness
```

- Training `8522948_[0-1]`, with task `0` for the baseline and task `1` for smoothness.
- Dependent validation `8522949_[0-1]`, scheduled after successful completion of both training tasks.
- Output `~/scratch/DONUT-NLL-smoothness-v2-results/smoothness-pair-v2-20261204-202408-AcjlUf`.
- Previous artifacts confirmed by the Killarney inventory: `DONUT-NLL/ckpts/donut-smoke-test/epoch=0-step=20.ckpt` and `DONUT-NLL-og/ckpts/donut-nll/epoch=29-step=228300.ckpt`. These are the smoke checkpoint and released baseline. Their budgets differ from the paired run. Prior `donut-v1` job `7126381` was `FAILED` with exit code `9:0` after 1:06:47. The cause is unverified.

Both Slurm scripts request three hours of runtime per array task. The training script saves a periodic checkpoint every 50 optimizer steps. The comparison CLI verifies optimizer steps and validation coverage and writes `comparison.json` and `comparison.csv` in the validation directory. The optional local TraDiE scorer revision is `74493c38338efe37491c95d073334169d0521216`. Update [SMOOTHNESS_RESULTS.json](SMOOTHNESS_RESULTS.json), the [experiment summary](SMOOTHNESS_EXPERIMENT.md) and the [Prism draft](SMOOTHNESS_REPORT.tex) with actual measurements after both arms finish.

### Strength sweep status

The sweep code is on `Andrew_Smoothness` at `9767bc6`. On December 5, 2026, training tasks `8527324_2` (`0.01`) and `8527324_3` (`0.10`) completed with `0:0` in 1:08:39 and 1:19:33 respectively. Corresponding validation tasks `8527325_2` and `8527325_3` completed with `0:0` in 3:00 and 3:18. The comparison accepted actual step 500, seed 0, effective batch size 64 and the original 1,000-scene, 4,358-target validation coverage for all four arms. The original `0` and `0.05` arms resumed mid-epoch, which can affect batch exposure order.

The user supplied the four-row CSV from `~/scratch/DONUT-NLL-smoothness-sweep-results/smoothness-sweep-v3-20261205-000658-MRlLbR/validation/comparison.csv`. The `0.05` arm led all four metrics. The `0.01` arm reduced jerk by 30.33% with slightly higher displacement errors. The `0.10` arm increased jerk by 38.69% and worsened all four metrics relative to baseline. Exact values, deltas and job provenance are in [SMOOTHNESS_RESULTS.json](SMOOTHNESS_RESULTS.json). [Comparison commands](SMOOTHNESS_EXPERIMENT.md#3-check-completion-and-compare-all-four-weights)

### Monitor the submitted run

```bash
squeue -r -j 8522948,8522949 -o '%.18i %.10T %.12M %.12L %R'
sacct -X -j 8522948,8522949 --format=JobID,State,Elapsed,ExitCode
RUN_DIR="$HOME/scratch/DONUT-NLL-smoothness-v2-results/smoothness-pair-v2-20261204-202408-AcjlUf"
tail -F "$RUN_DIR/logs/train-8522948_1.out"
```

The `squeue` timings show elapsed and remaining runtime. Task `0` is the baseline and task `1` is smoothness. A pending validation dependency is expected during training. `tail` follows the smoothness training log as it becomes available. A timed-out training arm can resume from its own periodic checkpoint if one exists. Validation needs a dependency on the successful replacement job if an original training task times out.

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

The code and recovery changes are already on `Andrew_Smoothness`. To push the measured results and report updates from the local checkout:

```text
git add -- SMOOTHNESS_EXPERIMENT.md SMOOTHNESS_PROGRESS.md SMOOTHNESS_REPORT.tex SMOOTHNESS_RESULTS.json
git diff --cached --check
git commit -m "Record four-weight Waymo smoothness validation results"
git push origin Andrew_Smoothness
```
