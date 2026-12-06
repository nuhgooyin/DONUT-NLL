#!/usr/bin/env bash
# Experiment 0010: lane speed limits as a map input (--speed_limit_input 1), fine-tuned from the
# released model with 0011's settings. Control: 0011's control runs. Trains and evaluates on Killarney.
# Run on the Mac after opening the shared SSH connections (ssh -fN killarney; trillium for 'speedlimits').
#
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh setup         # own folder, code + both patches, subset job
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh speedlimits   # train/val speed limits -> Killarney (md5-checked)
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh smoke         # runbook section 7 + short fine-tune
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh smoke-status
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh launch        # 2 fine-tunes on 8xH100 (asks y/N)
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh status
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh eval          # default + window pi=mean, as 0011;
#                                                                            # waits for each run's training job
#   bash experiments/0010-speedlimit-ft/run_0010_killarney.sh eval-status
#
# Killarney is shared with a teammate under the same login. Everything is written inside $E. $OG is
# only read (data, ground truth, released checkpoint; via symlinks), $W/DONUT-NLL (the teammate's repo)
# is never touched, and TraDiE runs from private copies inside $E.
set -euo pipefail
HOST=${HOST:-killarney}
W=/scratch/nuhgoyin
OG=$W/DONUT-NLL-og
E=$W/exp-0010-speedlimit-ft
EXCLUDE=${EXCLUDE:-kn117}       # kn117: faulty GPU (runbook); add kn169 for training (ran 3.4x slow on 2026-11-15)
SB="sbatch --account=aip-ajbonner --exclude=$EXCLUDE"
SB_L40S="$SB --gpus-per-node=l40s:1 --mem=64G"
NODE_H100x8="--gpus-per-node=h100:8 --ntasks-per-node=8 --cpus-per-task=6 --mem=0"
GT=$OG/samples/gt_val.pkl
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
TRILLIUM_E=/scratch/nuhgoyin/exp-0010-speedlimit-ft      # where the training speed limits were extracted
RUNS=${RUNS:-"0010-speedlimit-ft-r1 0010-speedlimit-ft-r2"}   # override to act on one run
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs.txt

remote() { ssh "$HOST" "bash -lc $(printf %q "$1")"; }
need_conn() {
    ssh -O check "$1" 2>/dev/null || {
        echo "No shared SSH connection to $1. Run 'ssh -fN $1' (approve Duo), then rerun." >&2; exit 1; }
}
job() { { grep "^$1=" "$JOBS" 2>/dev/null || true; } | tail -1 | cut -d= -f2; }
record() {   # keep only the job ID; refuse anything else
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }

# 0011's fine-tune (lr 5e-5 over 3 epochs, released settings incl. edge_limit 0.997, effective batch
# 64) on the same 40% subset, plus the speed-limit input. SPEED_LIMIT_DIR must reach the job.
FT_ARGS="--data_root data_sub040 --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --edge_limit 0.997 --init_ckpt $REL --speed_limit_input 1"
SL_EXPORT="--export=ALL,SPEED_LIMIT_DIR=$E/speed_limits"

case "${1:-}" in
setup)
    need_conn "$HOST"
    if [ ! -s "$REPO/data_manifests/train_shards000-399.txt" ]; then   # scene IDs of shards 0-399 (from 0009)
        need_conn trillium
        rsync -a "trillium:/scratch/nuhgoyin/exp-0009-velocity/data_manifests/train_shards000-399.txt" "$REPO/data_manifests/"
    fi
    [ "$(wc -l < "$REPO/data_manifests/train_shards000-399.txt")" -eq 194613 ] || { echo "error: manifest is not 194,613 scenes" >&2; exit 1; }
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts $E/data_manifests $E/speed_limits" \
        || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store \
          "$REPO/" "$HOST:$E/"
    rsync -a "$REPO/data_manifests/train_shards000-399.txt" "$HOST:$E/data_manifests/"
    remote "set -e; cd $E
        git apply patches/velocity_input.patch && git apply patches/speed_limit_input.patch
        grep -q speed_limit_input predictors/donut_nll.py && grep -q init_ckpt train_donut_nll.py && echo 'both patches applied'
        ln -s $OG/ckpts/donut-nll ckpts/donut-nll
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
        (cd TraDiE-policies-tune && git apply ../slurm/tradie_tune.patch)
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py && echo 'tune patch applied'
        wc -l < data_manifests/train_shards000-399.txt"
    # data_sub040: symlinks to the processed scenes of shards 0-399 inside $OG, plus a val link.
    # Killarney has no CPU-only partitions, so this runs as a short 1-GPU L40S job.
    id=$(remote "cd $E && $SB_L40S --parsable --export=ALL,SRC_ROOT=$OG/data \
        experiments/0010-speedlimit-ft/subset_link.sh")
    record subset "$id"
    ;;
speedlimits)
    need_conn "$HOST"; need_conn trillium
    mkdir -p "$REPO/data/speed_limits"
    rsync -a "trillium:$TRILLIUM_E/speed_limits/train.pkl" "$REPO/data/speed_limits/"
    for f in train.pkl val.pkl; do rsync -a "$REPO/data/speed_limits/$f" "$HOST:$E/speed_limits/"; done
    echo "== md5 (Trillium train / Mac / Killarney)"
    ssh trillium "md5sum $TRILLIUM_E/speed_limits/train.pkl"
    (cd "$REPO/data/speed_limits" && md5 -r train.pkl val.pkl)
    remote "cd $E/speed_limits && md5sum train.pkl val.pkl"
    ;;
smoke)
    need_conn "$HOST"
    sub=$(job subset); dep=
    if [ -n "$sub" ] && [ -n "$(remote "squeue -h -j $sub 2>/dev/null")" ]; then dep=--dependency=afterok:$sub; fi
    # 1) Runbook section 7 on this code copy with the released checkpoint, speed limits attached on load
    #    (the released model ignores them): checks the environment and the loading path.
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $OG/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        T=--export=ALL,TRADIE_DIR=$E/TraDiE-policies
        p=\$($SB_L40S --parsable --cpus-per-task=4 --time=0-00:30 --job-name=0010-smoke-preprocess \
            \$T,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl \
            slurm/preprocess_val.sh)
        s=\$($SB_L40S --parsable --dependency=afterok:\$p --time=0-00:30 --job-name=0010-smoke-sample \
            \$T,DATA_ROOT=smoke/data,SAVE_DIR=smoke,SPEED_LIMIT_DIR=$E/speed_limits slurm/sample.sh donut-nll)
        e=\$($SB_L40S --parsable --dependency=afterok:\$s --time=0-00:45 --job-name=0010-smoke-eval \
            \$T slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    # 2) A short speed-limit fine-tune on 2 H100s (tests DDP and the data path).
    t=$(remote "cd $E && rm -rf ckpts/0010-smoke && $SB --parsable --gpus-per-node=h100:2 --ntasks-per-node=2 \
        --cpus-per-task=6 --mem=128G --time=0-00:45 --job-name=0010-smoke $dep $SL_EXPORT slurm/train.sh \
        --name 0010-smoke $FT_ARGS --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002")
    record smoke_train "$t"
    echo "Smoke tests submitted. Then run: bash $0 smoke-status"
    ;;
smoke-status)
    need_conn "$HOST"
    ids=$(for k in subset smoke_preprocess smoke_sample smoke_eval smoke_train; do job $k; done | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID,JobName%24,State%14,Elapsed
        echo; echo '== subset (expect manifest IDs 194613, broken 0, missing 0)'
        grep -h -E 'manifest IDs|symlinks|missing from|val ->' slurm_logs/0010-subset-$(job subset).out 2>/dev/null
        echo; echo '== preprocess (expect: processed val scenes: 286, Scenes: 286, Agents: 9842)'
        grep -h -E 'processed val scenes|Scenes:|Agents:' slurm_logs/*-$(job smoke_preprocess).out 2>/dev/null
        echo; echo '== sample (expect: Saved 286 scenes / 1268 agents)'
        grep -h -E 'Saved|rror' slurm_logs/*-$(job smoke_sample).out 2>/dev/null
        echo; echo '== scores (naive 0.478-0.495 / 0.448-0.465 / 0.145-0.155 / 1.225-1.245; window 0.55-0.61 / 0.54-0.60 / 0.055-0.095; fde_adam 0.88-0.94)'
        tr '\\r' '\\n' < slurm_logs/0010-smoke-eval-$(job smoke_eval).out 2>/dev/null | grep -E '^===|^(soft_map|map|min_fde|miss_rate) '
        echo; echo '== fine-tune smoke (expect no Traceback/error/NaN, an Initialized from line, PASS)'
        L=slurm_logs/0010-smoke-$(job smoke_train).out; ls -l \$L; grep -h -i -E 'traceback|error|nan' \$L | head -5
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        python experiments/0010-speedlimit-ft/check_ft.py ckpts/0010-smoke $REL 1 \$L"
    ;;
launch)
    need_conn "$HOST"
    read -r -p "Smoke tests checked and passing? Launching 2 fine-tunes on 8xH100. [y/N] " ok
    [ "$ok" = y ] || { echo "Not launched."; exit 1; }
    for r in r1 r2; do
        id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0010-speedlimit-ft-$r \
            $SL_EXPORT slurm/train.sh --name 0010-speedlimit-ft-$r $FT_ARGS")
        record "train_$r" "$id"
    done
    echo "Launched. A run that hits its time limit resumes if you resubmit the same command."
    ;;
resume)
    # Resubmit one run's training with the same command (it resumes from the newest checkpoint in
    # ckpts/<name>/), starting after the current job ends if it is still queued or running.
    need_conn "$HOST"
    r=${2:?usage: resume r1|r2}; prev=$(job "train_$r"); dep=
    if [ -n "$prev" ] && [ -n "$(remote "squeue -h -j $prev 2>/dev/null")" ]; then dep=--dependency=afterany:$prev; fi
    id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0010-speedlimit-ft-$r $dep \
        $SL_EXPORT slurm/train.sh --name 0010-speedlimit-ft-$r $FT_ARGS")
    record "train_$r" "$id"
    ;;
status)
    need_conn "$HOST"
    remote "cd $E; squeue -u \$USER -o '%i %j %T %M %l %R' | grep -E 'JOBID|0010'
        for f in \$(ls -t slurm_logs/0010-speedlimit-ft-*.out 2>/dev/null | head -2); do echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -v '^\\s*\$' | tail -3 | cut -c1-160; done
        ls ckpts/0010-speedlimit-ft-r*/ 2>/dev/null"
    ;;
eval)
    need_conn "$HOST"
    # Each run's sampling waits for that run's training job (if still queued or running) to succeed,
    # so the evaluation can be submitted before training ends. A failed or timed-out run never starts it.
    PAIRS=
    for n in $RUNS; do
        t=$(job "train_${n##*-}"); dep=none
        if [ -n "$t" ] && [ -n "$(remote "squeue -h -j $t 2>/dev/null")" ]; then dep=$t; fi
        PAIRS="$PAIRS $n:$dep"
    done
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        P=experiments/0011-velocity-ft/policies_shared.sh
        for item in $PAIRS; do
            n=\${item%%:*}; tr=\${item#*:}; dep=; [ \"\$tr\" = none ] || dep=--dependency=afterok:\$tr
            k=\${n#0010-}; d=samples/eval/\$n-default; t=samples/eval/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-04:00 --job-name=0010k-sample-\$k \$dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/eval,SPEED_LIMIT_DIR=$E/speed_limits slurm/sample.sh \$n)
            a=\$($SB_L40S --parsable --array=0-15 --dependency=afterok:\$s --job-name=0010k-pol-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies \$P samples/eval/\$n-val.pkl $GT \$d)
            m=\$($SB_L40S --parsable --dependency=afterok:\$a --job-name=0010k-merge-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$d)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$a --job-name=0010k-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$d,CLEANUP_SRC=1 \
                \$P samples/eval/\$n-val.pkl $GT \$t)
            m2=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0010k-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo eval_sample_\$k=\$s; echo eval_pol_\$k=\$a; echo eval_merge_\$k=\$m
            echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m2
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Evaluation submitted. Then run: bash $0 eval-status"
    ;;
eval-status)
    need_conn "$HOST"
    ids=$(grep -E '^eval_' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%28,State%14,Elapsed | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Saved|rror' slurm_logs/0010k-sample-*.out 2>/dev/null
        grep -h 'shared=' slurm_logs/0010k-pol-*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0010k-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,14p "$0"; exit 1 ;;
esac
