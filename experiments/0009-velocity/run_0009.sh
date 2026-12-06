#!/usr/bin/env bash
# Experiment 0009: measured velocity as a model input, trained on Trillium.
# Run on the Mac, from anywhere, after opening the shared SSH connection: ssh -fN trillium
#
#   bash experiments/0009-velocity/run_0009.sh check          # connection, cluster health, quota, data
#   bash experiments/0009-velocity/run_0009.sh setup          # own code copy + patch + data subset job
#   bash experiments/0009-velocity/run_0009.sh smoke          # smoke tests (run after setup)
#   bash experiments/0009-velocity/run_0009.sh smoke-status   # results + pass/fail of the smoke tests
#   bash experiments/0009-velocity/run_0009.sh launch [--with-baseline]   # the two real runs (+ optional r3 baseline)
#   bash experiments/0009-velocity/run_0009.sh status         # queue and the tail of each training log
#
# Nothing here touches the shared repo on Trillium ($M) except reading its data and released checkpoint.
set -euo pipefail
HOST=${HOST:-trillium}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL                  # shared repo: data/ and ckpts/donut-nll are linked read-only
E=$W/exp-0009-velocity          # this experiment's own copy of the code
SB="sbatch --account=def-ajbonner"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs.txt             # job IDs, so smoke-status/status know what to look at

remote() { ssh "$HOST" "bash -lc $(printf %q "$1")"; }
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { grep "^$1=" "$JOBS" 2>/dev/null | tail -1 | cut -d= -f2; }
record() {   # keep only the job ID (last line, before any ";cluster"); refuse anything else
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }

TRAIN_ARGS="--data_root data_sub040 --batch_size 8 --checkpoint_social --max_epochs 10 --decay_epochs 10 --limit_val_batches 0.1"

case "${1:-}" in
check)
    need_conn
    remote "echo '== recent jobs (system cancellations show as CANCELLED by 0 / NODE_FAIL)'
            sacct -u \$USER -S now-3days -X -o JobID,JobName%28,State%20,Elapsed | tail -15
            echo '== queue'; squeue -u \$USER
            echo '== cluster'; sinfo -s
            echo '== quota'; diskusage_report 2>/dev/null | head -20
            echo '== data and checkpoint'
            ls -d $M/data/waymo/raw/training $M/data/waymo/processed/train $M/data/waymo/processed/val $M/ckpts/donut-nll $W/TraDiE-policies"
    ;;
setup)
    need_conn
    ssh "$HOST" "mkdir -p $E/slurm_logs"
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude jobs.txt \
          "$REPO/" "$HOST:$E/"
    remote "set -e; cd $E
            git apply --check patches/velocity_input.patch && git apply patches/velocity_input.patch
            grep -q velocity_input predictors/donut_nll.py && echo 'patch applied'
            ln -sfn $M/data data
            mkdir -p ckpts && ln -sfn $M/ckpts/donut-nll ckpts/donut-nll"
    id=$(remote "cd $E && $SB --parsable --gpus-per-node=1 experiments/0009-velocity/subset_040.sh")
    record subset "$id"
    echo "Setup done. The data subset job takes up to ~1 h; 'smoke' can be submitted now (it waits for it)."
    ;;
smoke)
    need_conn
    # Wait for the subset job only while it is still queued or running: once it has finished and
    # left Slurm's memory, afterok on it is refused ("Job dependency problem").
    sub=$(job subset); dep=
    if [ -n "$sub" ] && [ -n "$(remote "squeue -h -j $sub 2>/dev/null")" ]; then dep=--dependency=afterok:$sub; fi
    # 1) The runbook's standard smoke test (section 7) on this code copy, with the released checkpoint:
    #    checks the environment and that the patch leaves the default (no-velocity) model unchanged.
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $M/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        p=\$($SB --parsable --gpus-per-node=1 --cpus-per-task=4 --time=0-00:20 --job-name=0009-smoke-preprocess \
            --export=ALL,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl \
            slurm/preprocess_val.sh)
        s=\$($SB --parsable --gpus-per-node=1 --dependency=afterok:\$p --time=0-00:20 --job-name=0009-smoke-sample \
            --export=ALL,DATA_ROOT=smoke/data,SAVE_DIR=smoke slurm/sample.sh donut-nll)
        e=\$($SB --parsable --gpus-per-node=1 --dependency=afterok:\$s --time=0-00:30 --job-name=0009-smoke-eval \
            slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    # 2) A short velocity training run on 1 GPU (about 200 batches, 1 epoch) on the real data subset.
    t=$(remote "cd $E && rm -rf ckpts/0009-velocity-smoke && $SB --parsable --gpus-per-node=1 --ntasks-per-node=1 \
        --time=0-00:45 --job-name=0009-velocity-smoke $dep slurm/train.sh --name 0009-velocity-smoke \
        $TRAIN_ARGS --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002 --velocity_input 1")
    record smoke_train "$t"
    echo "Smoke tests submitted (~1 h). Then run: bash $0 smoke-status"
    ;;
smoke-status)
    need_conn
    ids=$(for k in subset smoke_preprocess smoke_sample smoke_eval smoke_train; do job $k; done | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID,JobName%28,State%20,Elapsed
        echo; echo '== subset (expect: manifest scenes: 194613, broken: 0, missing: 0)'
        grep -h -E 'raw files|manifest|symlinks|missing|val ->|error' slurm_logs/0009-subset-$(job subset).out 2>/dev/null
        echo; echo '== preprocess (expect: processed val scenes: 286, Scenes: 286 Agents: 9842)'
        grep -h -E 'processed val scenes|Scenes:' slurm_logs/*-$(job smoke_preprocess).out 2>/dev/null
        echo; echo '== sample (expect: Saved 286 scenes / 1268 agents)'
        grep -h 'Saved' slurm_logs/*-$(job smoke_sample).out 2>/dev/null
        echo; echo '== scores (pass ranges: naive soft_map 0.478-0.495 map 0.448-0.465 miss 0.145-0.155 minFDE 1.225-1.245;'
        echo '   mAP_rectangles soft_map 0.55-0.61 map 0.54-0.60 miss 0.055-0.095; fde_adam minFDE 0.88-0.94)'
        tail -30 slurm_logs/*-$(job smoke_eval).out 2>/dev/null
        echo; echo '== velocity training (expect no Traceback/nan, a checkpoint, and PASS)'
        grep -h -i -E 'traceback|error|nan' slurm_logs/0009-velocity-smoke-$(job smoke_train).out 2>/dev/null | head -5
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        python experiments/0009-velocity/check_velocity_ckpt.py ckpts/0009-velocity-smoke"
    ;;
launch)
    need_conn
    read -r -p "Smoke tests checked and passing? Launching 2 x 18 h runs on 4xH100. [y/N] " ok
    [ "$ok" = y ] || { echo "Not launched."; exit 1; }
    for r in r1 r2; do
        id=$(remote "cd $E && $SB --parsable --gpus-per-node=4 --job-name=0009-velocity-$r slurm/train.sh \
            --name 0009-velocity-sub040-$r $TRAIN_ARGS --velocity_input 1")
        record "train_$r" "$id"
    done
    if [ "${2:-}" = --with-baseline ]; then
        id=$(remote "cd $E && $SB --parsable --gpus-per-node=4 --job-name=0009-baseline-r3 slurm/train.sh \
            --name 0009-baseline-sub040-r3 $TRAIN_ARGS")
        record train_baseline_r3 "$id"
    fi
    echo "Launched. A run that hits the 24 h limit resumes if you resubmit the same command."
    ;;
status)
    need_conn
    remote "cd $E; squeue -u \$USER
        for f in \$(ls -t slurm_logs/0009-*.out 2>/dev/null | head -4); do echo; echo \"== \$f\"; tail -c 600 \$f; echo; done"
    ;;
*)
    sed -n 2,12p "$0"; exit 1 ;;
esac
