# DONUT-NLL smoothness experiment

## Objective and status

Does a smoothness penalty reduce acceleration and jerk in predicted trajectories while preserving forecasting accuracy? We evaluate the original DONUT-NLL loss and three regularization weights, `0.01`, `0.05`, and `0.10`, using a common architecture and the same validation scenes.

**Four-weight native Waymo validation completed on Killarney.** All four models finished at 500 optimizer steps and predicted the same 4,358 targets in 1,000 validation scenes. The baseline and `0.05` arm resumed from periodic checkpoints after GPU memory exhaustion. The `0.01` and `0.10` arms used social attention activation checkpointing from the start. See [the progress log](SMOOTHNESS_PROGRESS.md) and [machine-readable results](SMOOTHNESS_RESULTS.json).

## Method

For a mixture mode's predicted XY mean position $p_{i,k,t}$ in metres, compute its second position difference $p_{i,k,t+2}-2p_{i,k,t+1}+p_{i,k,t}$. For each proposer and refiner prediction distribution, including the horizon-shifted auxiliary distributions, average the squared Euclidean norm over modes and fully valid future triples. An empty distribution contributes zero. Sum the distribution means and add $\lambda_{\rm smooth}$ times that sum to the original objective. Waymo samples every 0.1 s. The training penalty has units of m² because it uses unscaled differences. The zero-weight branch returns the original loss. Lightning logs the separate smoothness term when the weight is positive and synchronizes loss logging across ranks. Rank-local microbatch losses are normalized before gradient averaging.

Validation evaluates six deterministic full-horizon mixture means, using their final-step mixture probabilities. Native 10 Hz minADE averages error over each agent's valid future frames and selects the lowest-error mode. Native minFDE selects the closest mode at the agent's last valid future frame. Both are averaged across target agents with valid futures. Mean acceleration uses the magnitude of the second difference divided by $0.1^2$. Mean jerk uses the magnitude of the third difference divided by $0.1^3$. Each metric probability-weights mode magnitudes within a window and pools valid agent-windows equally. Acceleration needs three consecutive valid positions and jerk needs four.

The optional [TraDiE scorer](https://github.com/MKnoche/TraDiE-policies/blob/74493c38338efe37491c95d073334169d0521216/eval_waymo.py) computes Waymo-style metrics on the same native modes, downsampled to 2 Hz at 0.5, 1.0, …, 8.0 seconds. This protocol uses the native mode paths and scores. The historical team runs additionally applied TraDiE policies to stochastic distribution samples. The scorer operates on the validation split and preserves all ground-truth agents in each scored scene for overlap computation.

## Reproduce on Killarney

Log in with your Alliance account and Duo. Commit and push the changes from your local checkout using [the GitHub handoff](SMOOTHNESS_PROGRESS.md#github-handoff) before pulling `Andrew_Smoothness` on Killarney. Use the project environment with CUDA PyTorch and PyG. The team runbook on `origin/main` covers setup. The commands assume the previous data location and `.venv`. Edit those variables if your paths differ. `DATA_ROOT` is the parent of `waymo/processed/{train,val}`.

To check the previous jobs and checkpoint names from a Killarney login shell:

```bash
cd "$HOME/scratch/DONUT-NLL"
sacct -u "$USER" -S 2026-11-01 -X --format=JobID%18,JobName%45,State,Elapsed,ExitCode | grep -E 'JobID|donut|smoothness-pair'
for root in "$HOME/scratch/DONUT-NLL" "$HOME/scratch/DONUT-NLL-og"; do
  for model in donut-v1-smoothness-test donut-smoke-test donut-nll; do
    dir="$root/ckpts/$model"
    if [ -d "$dir" ]; then
      find "$dir" -maxdepth 1 -type f -name '*.ckpt' -size +0c -printf '%p %s bytes\n'
    fi
  done
done
```

A nonempty `.ckpt` is a candidate model. The job history and logs help establish how far training ran. A successful inference job confirms the checkpoint actually loads and predicts. The `donut-nll` path is the team's released baseline if it is present. Reuse a past arm in the comparison only if its training configuration and budget match the other arm.

Submit the two training arms and their dependent validation array. `mktemp` creates a fresh `smoothness-pair-v2-*` directory under `$HOME/scratch/DONUT-NLL-smoothness-v2-results`, outside the repository. Slurm job names use the same unique prefix. Keep the printed job IDs and output path for later checks.

```bash
cd "$HOME/scratch/DONUT-NLL"
git switch Andrew_Smoothness
git pull --ff-only origin Andrew_Smoothness

export DATA_ROOT="$HOME/scratch/DONUT-NLL-og/data"
export PYTHON_BIN="$PWD/.venv/bin/python"  # or "$HOME/envs/donut/bin/python"
export ACCOUNT=aip-ajbonner
export SEED=0 NUM_WORKERS=4
STEPS=500
VAL_SCENES=1000

test -x "$PYTHON_BIN" && test -d "$DATA_ROOT/waymo/processed/train" && test -d "$DATA_ROOT/waymo/processed/val" || exit 1
OUTPUT_ROOT="$HOME/scratch/DONUT-NLL-smoothness-v2-results"
mkdir -p "$OUTPUT_ROOT"
RUN_DIR=$(mktemp -d "$OUTPUT_ROOT/smoothness-pair-v2-$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
export RUN_DIR
RUN_NAME=${RUN_DIR##*/}
mkdir -p "$RUN_DIR/logs"

train=$(sbatch --parsable --job-name="${RUN_NAME}-train" --account="$ACCOUNT" --gpus-per-node=h100:4 \
  --ntasks-per-node=4 --mem=128G --output="$RUN_DIR/logs/train-%A_%a.out" \
  slurm/smoothness_train.sh "$DATA_ROOT" "$RUN_DIR" "$STEPS")

val=$(sbatch --parsable --job-name="${RUN_NAME}-val" --account="$ACCOUNT" --gpus-per-node=h100:1 \
  --mem=64G --dependency="afterok:${train%%;*}" --output="$RUN_DIR/logs/val-%A_%a.out" \
  slurm/smoothness_validate.sh "$DATA_ROOT" "$RUN_DIR" "$VAL_SCENES")

printf 'Train %s\nValidation %s\nOutput %s\n' "$train" "$val" "$RUN_DIR"
squeue -j "${train%%;*},${val%%;*}"
```

Each arm consumes 32,000 scene exposures at 500 optimizer steps, batch 2 per GPU and accumulation 8 on four GPUs. Allow roughly 45–90 minutes per arm at 6–12 scenes/sec, plus queue time and validation. This is a planning estimate from historical throughput, with no timing measured for this pair. When four-GPU slots or time are scarce, use `STEPS=100` and `--gpus-per-node=h100:1 --ntasks-per-node=1` for both arms. If you already have the team's released checkpoint, export `INIT_CHECKPOINT=/absolute/path/to/the/trusted.ckpt` before submitting to run both arms from those same weights with new optimizers. Record that as fine-tuning. The default above trains from scratch.

The job arrays map task `0` to the baseline and task `1` to smoothness. They write periodic and final checkpoints to `ckpts/{baseline,smoothness}/last.ckpt` under `RUN_DIR`, Lightning CSVs to `csv_logs/`, and metrics and 2 Hz prediction exports to `validation/`. The final training log should record the actual optimizer step. The default validation subset is the first 1,000 sorted processed scene filenames. Set `VAL_SCENES=0` to use the full validation split. To preserve a completed subset, submit full validation with `--export=ALL,VALIDATION_DIR="$RUN_DIR/validation-full"` and use that directory for comparison. An interrupted job with an existing checkpoint can be resubmitted with the same training options, `--array` set to its failed task ID, and `--export=ALL,RESUME=1`. Record any interruption in the report.

### Resume after the baseline GPU OOM

The baseline log shows GPU memory exhaustion in the refiner's social attention and a 104 MiB `last.ckpt` exists. The updated training wrapper defaults to `--checkpoint_social`, which recomputes social attention activations during the backward pass to reduce memory. The flag preserves the model parameters, loss, batch size and optimizer budget. The team runbook records this technique for crowded Waymo scenes. Treat a mid-epoch resume as a limitation because it can alter the sequence of training batches.

Use the original run directory and checkpoint to resume. Both retries have already completed. The command below records how they were submitted and restores the environment for validation.

```bash
cd "$HOME/scratch/DONUT-NLL"
git pull --ff-only origin Andrew_Smoothness
export DATA_ROOT="$HOME/scratch/DONUT-NLL-og/data"
export PYTHON_BIN="$PWD/.venv/bin/python"
export ACCOUNT=aip-ajbonner
RUN_DIR="$HOME/scratch/DONUT-NLL-smoothness-v2-results/smoothness-pair-v2-20261204-202408-AcjlUf"
RUN_NAME=${RUN_DIR##*/}

resume_arm() {
  sbatch --parsable --array="$1" --job-name="${RUN_NAME}-resume-$1" \
    --export=ALL,RESUME=1,CHECKPOINT_SOCIAL=1,BATCH_SIZE=2,ACC_BATCH_SIZE=64,SEED=0,NUM_WORKERS=4 \
    --account="$ACCOUNT" --gpus-per-node=h100:4 --ntasks-per-node=4 --mem=128G \
    --output="$RUN_DIR/logs/resume-%A_%a.out" slurm/smoothness_train.sh "$DATA_ROOT" "$RUN_DIR" 500
}

sacct -X -j 8524746,8524878 --format=JobID,State,Elapsed,ExitCode
```

Check that each recovery job wrote its final checkpoint at step 500. Then submit replacement validation directly, since both recovery jobs completed.

```bash
if grep -F 'at optimizer step 500' "$RUN_DIR/logs/resume-8524746_0.out" &&
   grep -F 'at optimizer step 500' "$RUN_DIR/logs/resume-8524878_1.out"; then
  val=$(sbatch --parsable --job-name="${RUN_NAME}-val-retry" --account="$ACCOUNT" \
    --gpus-per-node=h100:1 --mem=64G --output="$RUN_DIR/logs/val-%A_%a.out" \
    slurm/smoothness_validate.sh "$DATA_ROOT" "$RUN_DIR" 1000)
  printf 'Replacement validation %s\n' "$val"
else
  printf 'Check the final optimizer step in both resume logs before submitting validation.\n'
fi
```

### Check that the model works

```bash
sacct -X -j "${train%%;*},${val%%;*}" --format=JobID,JobName%45,State,Elapsed,ExitCode
tail -n 20 "$RUN_DIR/logs/train-${train%%;*}_1.out"
ls -lh "$RUN_DIR"/ckpts/{baseline,smoothness}/last.ckpt
ls -lh "$RUN_DIR"/validation/*-val.metrics.json
```

Look for `COMPLETED` and `0:0` in `sacct`, finite training loss, and a log line showing that each `last.ckpt` was saved at the configured optimizer step budget (500 by default). The regularized arm logs `train_smooth_step` separately in its Lightning CSV. A periodic `last.ckpt` can exist during an unfinished run. The validation JSON confirms inference and records the loaded optimizer step, regularization weight, coverage, and metrics. Use the paired comparison to judge whether the penalty helped.

To check an existing trusted checkpoint before waiting for new training, set `CKPT` to one of the paths found above and run a 32-scene inference smoke test on a compute node. Use the same `DATA_ROOT`, `PYTHON_BIN`, `ACCOUNT`, and `OUTPUT_ROOT` as above. This is optional for the paired run, whose validation already tests checkpoint loading.

```bash
CKPT=/absolute/path/to/existing.ckpt
module load StdEnv/2023 python/3.11 scipy-stack
CHECK_DIR=$(mktemp -d "$OUTPUT_ROOT/model-check-v2-XXXXXX")
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 srun --account="$ACCOUNT" --gpus-per-node=h100:1 \
  --mem=32G --time=00:20:00 "$PYTHON_BIN" -u sample_donut_nll.py existing-model-check \
  --checkpoint "$CKPT" --data_root "$DATA_ROOT" --save_dir "$CHECK_DIR" \
  --split val --batch_size 2 --num_workers 2 --max_scenes 32 --metrics_only
cat "$CHECK_DIR/existing-model-check-val.metrics.json"
```

After both validation jobs succeed, write the paired native metrics and deltas. The scoring job below also includes these metrics when the TraDiE checkout and ground-truth pickle are ready.

```bash
module load StdEnv/2023 python/3.11 scipy-stack
"$PYTHON_BIN" compare_smoothness.py "$RUN_DIR/validation" --expected_steps "$STEPS"
```

For all six Waymo-style metrics, use the shared ground-truth pickle and the team-pinned TraDiE-policies checkout. Submit this after both validation tasks complete. If either path differs on Killarney, locate it through the team runbook. Scoring runs on a compute node. [Pinned TraDiE-policies checkout](https://github.com/MKnoche/TraDiE-policies/tree/74493c38338efe37491c95d073334169d0521216)

```bash
TRADIE_DIR="$HOME/scratch/TraDiE-policies"
GT_PATH="$HOME/scratch/DONUT-NLL-og/samples/gt_val.pkl"
if test "$(git -C "$TRADIE_DIR" rev-parse HEAD)" = 74493c38338efe37491c95d073334169d0521216 &&
   test -s "$GT_PATH"; then
  score=$(sbatch --parsable --job-name="${RUN_DIR##*/}-score" --account="$ACCOUNT" --gpus-per-node=l40s:1 \
    --mem=64G --output="$RUN_DIR/logs/score-%j.out" \
    slurm/smoothness_score.sh "$RUN_DIR/validation" "${STEPS:-500}" \
    --tradie_dir "$TRADIE_DIR" --gt_path "$GT_PATH")
  printf 'Scoring %s\n' "$score"
else
  printf 'Check the TraDiE checkout revision and the ground-truth path.\n'
fi
```

`validation/comparison.json` stores evaluation coverage, checkpoints, scorer revision and signed deltas. `validation/comparison.csv` has one row per arm. Copy those small files back after review and update the status and table below. Keep prediction pickles, run logs and checkpoints on the cluster.

If your group has no validation ground-truth pickle, generate it on a compute node using the TraDiE environment with TensorFlow and `waymo-open-dataset`. Use the raw validation TFRecords that match your processed scene split.

```bash
python "$TRADIE_DIR/prepare_waymo_gt.py" \
  --raw_dir "$DATA_ROOT/waymo/raw/validation" --gt_path "$RUN_DIR/gt_val.pkl"
```

## Results and interpretation

All four models used seed 0, an effective batch size of 64, and 500 optimizer steps. Native 10 Hz validation used the same 1,000 scenes and 4,358 target agents. Lower values are preferable for all four reported metrics.

| Model | λ | Steps | Native minADE (m) | Native minFDE (m) | Mean acceleration (m/s²) | Mean jerk (m/s³) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 500 | 22.99 | 46.80 | 15.65 | 275.20 |
| Smoothness | 0.01 | 500 | 23.23 | 47.17 | 10.73 | 191.73 |
| Smoothness | 0.05 | 500 | 22.52 | 45.86 | 10.49 | 183.22 |
| Smoothness | 0.10 | 500 | 23.23 | 47.74 | 20.70 | 381.68 |

The `0.05` arm had the lowest value on every metric. Relative to baseline, it reduced mean acceleration by 32.97% and jerk by 33.42%, while native minADE and minFDE decreased by 2.04% and 2.01%. The `0.01` arm reduced jerk by 30.33% with small increases in both displacement errors. The `0.10` arm increased all four metrics, including jerk by 38.69%. The observed relationship between regularization weight and forecast smoothness is nonmonotonic in this sweep. The `0.05` setting is the strongest candidate for a longer run.

Absolute displacement errors remained high at 500 steps. One seed and a capped validation set limit the strength of the result. The baseline and `0.05` resumed mid-epoch, which can change the sequence of training batches relative to the two uninterrupted arms. Lower acceleration and jerk can also reflect suppression of legitimate braking or turning. Longer training and repeated seeds would help establish whether the ranking generalizes. Waymo-style soft mAP, mAP, miss rate and overlap rate await scoring. Generalization to the official Waymo test set remains unmeasured. [LaTeX draft for Prism](SMOOTHNESS_REPORT.tex)

## Run the 0.01 and 0.10 sweep on Killarney

This follow-up tests whether a lighter penalty (`0.01`) can retain some of the smoothness benefit and whether a stronger penalty (`0.10`) causes an accuracy trade-off. Train each new arm from scratch for 500 optimizer steps, with the same seed 0, processed Waymo data, architecture, four H100s, and effective batch size 64 as the original pair. Use social attention activation checkpointing from the start to avoid the earlier peak memory issue. Validate on the same first 1,000 sorted scenes. Reuse the existing `0` and `0.05` exports. Those two arms resumed mid-epoch after GPU memory exhaustion, so batch exposure order may differ across the four runs.

| Slurm task | Weight | Checkpoint directory under the sweep run |
|---:|---:|---|
| 2 | 0.01 | `ckpts/smoothness-0.01/` |
| 3 | 0.10 | `ckpts/smoothness-0.10/` |

Use jerk as the main smoothness metric and acceleration as a check. Prefer a smoother arm whose native minADE and minFDE both match or improve on the baseline. Compare the observed accuracy and smoothness changes against `0.05` before choosing a weight for a longer run. One seed and a short budget make this an exploratory comparison.

### 1. Push the sweep changes and pull them on Killarney

Run these commands in the local checkout.

```text
git add -- compare_smoothness.py slurm/smoothness_train.sh slurm/smoothness_validate.sh SMOOTHNESS_EXPERIMENT.md SMOOTHNESS_PROGRESS.md SMOOTHNESS_REPORT.tex SMOOTHNESS_RESULTS.json
git diff --cached --check
git commit -m "Add Waymo smoothness weight sweep"
git push origin Andrew_Smoothness
```

Then run on Killarney. The preflight checks that both original exports are available before allocating GPUs for the sweep.

```bash
cd "$HOME/scratch/DONUT-NLL"
git pull --ff-only origin Andrew_Smoothness
export DATA_ROOT="$HOME/scratch/DONUT-NLL-og/data"
export PYTHON_BIN="$PWD/.venv/bin/python"
export ACCOUNT=aip-ajbonner
export BATCH_SIZE=2 ACC_BATCH_SIZE=64 SEED=0 NUM_WORKERS=4
export EVAL_BATCH_SIZE=2 EVAL_SEED=0 CHECKPOINT_SOCIAL=1 CHECKPOINT_INTERVAL=50 RESUME=0
unset INIT_CHECKPOINT VALIDATION_DIR
REFERENCE_RUN_DIR="$HOME/scratch/DONUT-NLL-smoothness-v2-results/smoothness-pair-v2-20261204-202408-AcjlUf"
SWEEP_OUTPUT_ROOT="$HOME/scratch/DONUT-NLL-smoothness-sweep-results"

if test -x "$PYTHON_BIN" && test -d "$DATA_ROOT/waymo/processed/train" &&
   test -d "$DATA_ROOT/waymo/processed/val" &&
   test -s "$REFERENCE_RUN_DIR/validation/baseline-val.metrics.json" &&
   test -s "$REFERENCE_RUN_DIR/validation/smoothness-val.metrics.json"; then
  mkdir -p "$SWEEP_OUTPUT_ROOT" &&
  SWEEP_RUN_DIR=$(mktemp -d "$SWEEP_OUTPUT_ROOT/smoothness-sweep-v3-$(date +%Y%m%d-%H%M%S)-XXXXXX") &&
  mkdir -p "$SWEEP_RUN_DIR/logs" && printf 'Sweep output %s\n' "$SWEEP_RUN_DIR"
else
  printf 'Check the Python, Waymo data, and reference validation paths.\n'
fi
```

### 2. Submit training and validation

Run this after the preflight prints the new output directory. Save the directory and job IDs. Each training task has three hours. Budget about 60–90 minutes of training time per arm and about 10 minutes of validation per arm, plus queue time. The two tasks can overlap when resources are available.

```bash
if test -n "${SWEEP_RUN_DIR:-}" && test -d "$SWEEP_RUN_DIR/logs"; then
  sweep_train=$(sbatch --parsable --array=2-3 --job-name="${SWEEP_RUN_DIR##*/}-train" \
    --account="$ACCOUNT" --gpus-per-node=h100:4 --ntasks-per-node=4 --mem=128G \
    --output="$SWEEP_RUN_DIR/logs/train-%A_%a.out" \
    slurm/smoothness_train.sh "$DATA_ROOT" "$SWEEP_RUN_DIR" 500) &&
  printf 'Sweep training %s\n' "$sweep_train" &&
  sweep_val=$(sbatch --parsable --array=2-3 --job-name="${SWEEP_RUN_DIR##*/}-val" \
    --account="$ACCOUNT" --gpus-per-node=h100:1 --mem=64G \
    --dependency="afterok:${sweep_train%%;*}" --output="$SWEEP_RUN_DIR/logs/val-%A_%a.out" \
    slurm/smoothness_validate.sh "$DATA_ROOT" "$SWEEP_RUN_DIR" 1000) &&
  printf 'Sweep validation %s\n' "$sweep_val"
fi
```

### 3. Check completion and compare all four weights

```bash
squeue -r -j "${sweep_train%%;*},${sweep_val%%;*}" -o '%.18i %.10T %.12M %.12L %R'
sacct -X -j "${sweep_train%%;*},${sweep_val%%;*}" --format=JobID,State,Elapsed,ExitCode
```

After both validation tasks succeed, run the comparison. It verifies optimizer steps, training configuration, validation settings and scene coverage across all four arms. It saves its output in the new sweep directory.

```bash
"$PYTHON_BIN" compare_smoothness.py "$SWEEP_RUN_DIR/validation" \
  --reference_dir "$REFERENCE_RUN_DIR/validation" --expected_steps 500
cat "$SWEEP_RUN_DIR/validation/comparison.csv"
```

If task `2` or `3` times out and has a nonempty `last.ckpt`, resubmit that task with the original `SWEEP_RUN_DIR`, `--array=2` or `--array=3`, and `RESUME=1 sbatch` in the training command. Once both training tasks have succeeded, submit the two validation tasks again without the dependency on the original failed array. To score all four weights with TraDiE, use the earlier scoring command with `"$SWEEP_RUN_DIR/validation"` as the input and add `--reference_dir "$REFERENCE_RUN_DIR/validation"`.

## AI usage disclosure

I used OpenAI Codex to audit training, evaluation and Git history, identify loss masking and auxiliary horizon bugs, diagnose a CUDA out-of-memory failure, add social attention activation checkpointing, revise checkpoint and Waymo transform code, implement validation metrics and paired scoring, draft the SLURM scripts, and verify the code locally. Codex also helped design the weight sweep, summarize the validation results from my Killarney runs, and draft reproduction and report material. This disclosure covers the December 4–5, 2026 assistance.
