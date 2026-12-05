# DONUT-NLL smoothness experiment

## Objective and status

Does a smoothness penalty reduce acceleration and jerk in predicted trajectories while preserving forecasting accuracy? We compare the original DONUT-NLL loss with the same architecture and a smoothness weight of 0.05. Both arms use the same training provenance and validation scenes.

**Matched Waymo results pending.** Killarney baseline task `8522948_0` failed with CUDA out of memory after 28:59 and left a periodic checkpoint. Smoothness task `8522948_1` was still running in the last reported status. The cluster inventory also found a 20-step smoke checkpoint and the team's released 228,300-step model. The team experiment log reports that the released model reached soft mAP 0.5090, mAP 0.5060 and miss rate 0.0888 with the window policy, and minFDE 1.0087 m with the distance policy. These are historical benchmarks. See [the progress log](SMOOTHNESS_PROGRESS.md) and [machine-readable status](SMOOTHNESS_RESULTS.json).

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

Push the recovery patch from the local checkout, then pull it on Killarney. Use the original run directory and checkpoint to resume task `0`.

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

base_retry=$(resume_arm 0)
printf 'Baseline retry %s\n' "$base_retry"
sacct -X -j "${base_retry%%;*},8522948" --format=JobID,State,Elapsed,ExitCode
```

Keep the original smoothness task `8522948_1` if it succeeds. If it also fails with an OOM and has a periodic checkpoint at `$RUN_DIR/ckpts/smoothness/last.ckpt`, submit `smooth_train=$(resume_arm 1)` in the same shell and use that job ID below. Check that each resumed job restores the checkpoint and writes the final checkpoint at step 500. Once both training jobs succeed, replace the validation array that depended on the failed baseline.

```bash
# Use the retry job ID here if smoothness also had to resume.
smooth_train=${smooth_train:-8522948_1}
val=$(sbatch --parsable --job-name="${RUN_NAME}-val-retry" --account="$ACCOUNT" \
  --gpus-per-node=h100:1 --mem=64G --dependency="afterok:${base_retry%%;*}:${smooth_train%%;*}" \
  --output="$RUN_DIR/logs/val-%A_%a.out" slurm/smoothness_validate.sh "$DATA_ROOT" "$RUN_DIR" 1000)
printf 'Replacement validation %s\n' "$val"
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

After both validation jobs succeed, write the paired native metrics and deltas. Use the scoring job below instead if both the TraDiE checkout and the ground-truth pickle are ready.

```bash
module load StdEnv/2023 python/3.11 scipy-stack
"$PYTHON_BIN" compare_smoothness.py "$RUN_DIR/validation" --expected_steps "$STEPS"
```

For all six Waymo-style metrics, use the shared ground-truth pickle and the team-pinned [TraDiE-policies checkout](https://github.com/MKnoche/TraDiE-policies/tree/74493c38338efe37491c95d073334169d0521216). If either path differs on Killarney, locate it through the team runbook. Scoring runs on a compute node.

```bash
TRADIE_DIR="$HOME/scratch/TraDiE-policies"
GT_PATH="$HOME/scratch/DONUT-NLL-og/samples/gt_val.pkl"
test "$(git -C "$TRADIE_DIR" rev-parse HEAD)" = 74493c38338efe37491c95d073334169d0521216 && test -s "$GT_PATH" || exit 1

score=$(sbatch --parsable --job-name="${RUN_NAME}-score" --account="$ACCOUNT" --gpus-per-node=l40s:1 \
  --mem=64G --dependency="afterok:${val%%;*}" --output="$RUN_DIR/logs/score-%j.out" \
  slurm/smoothness_score.sh "$RUN_DIR/validation" "$STEPS" \
  --tradie_dir "$TRADIE_DIR" --gt_path "$GT_PATH")
printf 'Scoring %s\n' "$score"
sacct -j "${train%%;*},${val%%;*},${score%%;*}" -X --format=JobID,State,Elapsed,ExitCode
```

`validation/comparison.json` stores evaluation coverage, checkpoints, scorer revision and signed deltas. `validation/comparison.csv` has one row per arm. Copy those small files back after review and update the status and table below. Keep prediction pickles, run logs and checkpoints on the cluster.

If your group has no validation ground-truth pickle, generate it on a compute node using the TraDiE environment with TensorFlow and `waymo-open-dataset`. Use the raw validation TFRecords that match your processed scene split.

```bash
python "$TRADIE_DIR/prepare_waymo_gt.py" \
  --raw_dir "$DATA_ROOT/waymo/raw/validation" --gt_path "$RUN_DIR/gt_val.pkl"
```

## Results and interpretation

| Model | λ | Measured steps | Soft mAP | mAP | minADE (m) | minFDE (m) | Miss rate | Overlap rate | Accel. (m/s²) | Jerk (m/s³) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | Pending | — | — | — | — | — | — | — | — |
| Smoothness | 0.05 | Pending | — | — | — | — | — | — | — | — |

Report the paired change in jerk and acceleration alongside the change in both accuracy and miss rate. Smoother paths can lose legitimate braking or turning, so a reduction in either motion metric must be interpreted with forecasting performance. With one seed and a short budget, the comparison estimates behavior for that particular training regime. A validation subset adds sampling uncertainty. Future work includes longer matched runs, repeated seeds and a small weight sweep. Generalization to the official Waymo test set remains unmeasured. [LaTeX draft for Prism](SMOOTHNESS_REPORT.tex)

## AI usage disclosure

I used OpenAI Codex to audit training, evaluation and Git history, identify loss masking and auxiliary horizon bugs, diagnose a CUDA out-of-memory failure, add social attention activation checkpointing, revise checkpoint and Waymo transform code, implement validation metrics and paired scoring, draft the SLURM scripts, run local verification, and prepare reproduction and report material. The validation table remains pending cluster execution. This disclosure covers the December 4, 2026 assistance.
