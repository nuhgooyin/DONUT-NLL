#!/usr/bin/env bash
# Experiment 0015: more loss weight on the scored agents (catalogue D1), fine-tuned with 0013's recipe.
# Training side, on Killarney. Run on the Mac after opening the shared SSH connection (ssh -fN killarney).
#
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh setup     # own folder, code + patch stack, ref copy, subset
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh stage0    # GPU exactness check + step timing, 1 H100
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh stage0-status
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh drop-fast # stage 0 failed: revert fast_capped_edges
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh smoke     # runbook section 7 + 2-GPU fine-tunes (both arms)
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh smoke-status
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh launch    # 4 fine-tunes on 8xH100
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh resume <run>
#   bash experiments/0015-target-loss-ft/run_0015_killarney.sh status
#
# Killarney is shared with a teammate under the same login. Everything is written inside $E. $OG is only
# read (data, released checkpoint), exp-0012's scene scan is only read, and nothing else is touched.
set -euo pipefail
HOST=${HOST:-killarney}
W=/scratch/nuhgoyin
OG=$W/DONUT-NLL-og
E=$W/exp-0015-target-loss-ft
SCAN=$W/exp-0012-mapedges-ft/scan_sub040.tsv        # read only: agents per training scene (0012)
EXCLUDE=${EXCLUDE:-kn117,kn144,kn169,kn016,kn002}   # faulty or slow nodes seen in 0010-0013
SB="sbatch --account=aip-ajbonner --exclude=$EXCLUDE"
SB_L40S="$SB --gpus-per-node=l40s:1 --mem=64G"
NODE_H100x8="--gpus-per-node=h100:8 --ntasks-per-node=8 --cpus-per-task=6 --mem=0"
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
STACK="velocity_input map_edges sample_seed calib_sampling paired_sampling deterministic_sampling"
FT_BASE="--data_root data_sub040 --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --init_ckpt $REL --road_max_degree 100 --edge_limit 1"
arm_flag() { case "$1" in tgtw5) echo "--target_loss_weight 5";; tgtonly) echo "--target_loss_only";; *) echo "unknown arm $1" >&2; exit 1;; esac; }
RUNS=${RUNS:-"0015-tgtw5-ft-r1 0015-tgtw5-ft-r2 0015-tgtonly-ft-r1 0015-tgtonly-ft-r2"}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs.txt

remote() { ssh -o BatchMode=yes "$HOST" "bash -lc $(printf %q "$1")"; }   # BatchMode: never an interactive login
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { { grep "^$1=" "$JOBS" 2>/dev/null || true; } | tail -1 | cut -d= -f2; }
record() {
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }
queued() { [ -n "$1" ] && [ -n "$(remote "squeue -h -j $1 2>/dev/null")" ]; }
arm_args() { local r=$1; r=${r#0015-}; arm_flag "${r%%-ft-*}"; }

case "${1:-}" in
setup)
    need_conn
    [ "$(wc -l < "$REPO/data_manifests/train_shards000-399.txt")" -eq 194613 ] || { echo "error: manifest" >&2; exit 1; }
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts $E/data_manifests" \
        || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    EXCL=(--exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs --exclude slurm_logs
          --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' --exclude bench --exclude presentation
          --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store)
    rsync -a "${EXCL[@]}" "$REPO/" "$HOST:$E/"
    rsync -a "${EXCL[@]}" --exclude experiments "$REPO/" "$HOST:$E/ref_code/"
    rsync -a "$REPO/data_manifests/train_shards000-399.txt" "$HOST:$E/data_manifests/"
    remote "set -e; cd $E
        for p in $STACK fast_capped_edges target_loss_weight; do git apply patches/\$p.patch; done
        (cd ref_code && for p in $STACK; do git apply patches/\$p.patch; done)
        grep -q target_loss_weight predictors/donut_nll.py && grep -q 'full_pl' layers/donut_attentions.py \
            && ! grep -q full_pl ref_code/layers/donut_attentions.py && echo 'patch stack applied (ref copy without fast edges)'
        ln -s $OG/ckpts/donut-nll ckpts/donut-nll; mkdir -p ref_code/ckpts; ln -s $OG/ckpts/donut-nll ref_code/ckpts/donut-nll
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        sort -t\$'\\t' -k3,3nr $SCAN | head -16 | awk -F'\\t' '{print \"data_sub040/waymo/processed/train/\" \$2}' > crowded16.txt
        head -3 crowded16.txt; sort -t\$'\\t' -k3,3nr $SCAN | head -16 | cut -f3 | paste -sd' '"
    id=$(remote "cd $E && $SB_L40S --parsable --job-name=0015-subset --export=ALL,SRC_ROOT=$OG/data \
        experiments/0010-speedlimit-ft/subset_link.sh")
    record subset "$id"
    ;;
stage0)
    need_conn
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    id=$(remote "cd $E && $SB --parsable --gpus-per-node=h100:1 --cpus-per-task=8 --mem=128G --time=0-02:00 $dep \
        experiments/0015-target-loss-ft/stage0.sh")
    record stage0 "$id"
    ;;
stage0-status)
    need_conn
    remote "cd $E; sacct -j $(job stage0) -X -o JobID,State,Elapsed,NodeList
        grep -h -v -i warn slurm_logs/0015-stage0-$(job stage0).out | grep -E '==|scenes|PASS|FAIL|MISMATCH|median|rror'"
    ;;
drop-fast)
    need_conn
    remote "cd $E && git apply -R patches/fast_capped_edges.patch && ! grep -q full_pl layers/donut_attentions.py && echo 'fast edges reverted'"
    echo "FAST=dropped" >> "$JOBS"
    ;;
smoke)
    need_conn
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $OG/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        T=--export=ALL,TRADIE_DIR=$E/TraDiE-policies
        p=\$($SB_L40S --parsable --cpus-per-task=4 --time=0-00:30 --job-name=0015-smoke-preprocess \
            \$T,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl slurm/preprocess_val.sh)
        s=\$($SB_L40S --parsable --dependency=afterok:\$p --time=0-00:30 --job-name=0015-smoke-sample \
            \$T,DATA_ROOT=smoke/data,SAVE_DIR=smoke slurm/sample.sh donut-nll)
        e=\$($SB_L40S --parsable --dependency=afterok:\$s --time=0-00:45 --job-name=0015-smoke-eval \
            \$T slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    for arm in tgtw5 tgtonly; do
        t=$(remote "cd $E && rm -rf ckpts/0015-smoke-$arm && $SB --parsable --gpus-per-node=h100:2 --ntasks-per-node=2 \
            --cpus-per-task=6 --mem=128G --time=0-00:45 --job-name=0015-smoke-$arm $dep slurm/train.sh \
            --name 0015-smoke-$arm $FT_BASE $(arm_flag $arm) --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002")
        record "smoke_train_$arm" "$t"
    done
    ;;
smoke-status)
    need_conn
    ids=$(for k in subset smoke_preprocess smoke_sample smoke_eval smoke_train_tgtw5 smoke_train_tgtonly; do job $k; done | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID,JobName%24,State%14,Elapsed,NodeList
        echo; grep -h -E 'manifest IDs|symlinks|missing from|val ->' slurm_logs/0015-subset-$(job subset).out 2>/dev/null
        echo; grep -h -E 'processed val scenes|Scenes:|Agents:' slurm_logs/*-$(job smoke_preprocess).out 2>/dev/null
        grep -h -E 'Saved|rror' slurm_logs/*-$(job smoke_sample).out 2>/dev/null
        echo '== scores (naive 0.478-0.495 / 0.448-0.465 / 0.145-0.155 / 1.225-1.245; window 0.55-0.61 / 0.54-0.60 / 0.055-0.095; fde_adam 0.88-0.94)'
        tr '\\r' '\\n' < slurm_logs/0015-smoke-eval-$(job smoke_eval).out 2>/dev/null | grep -E '^===|^(soft_map|map|min_fde|miss_rate) '
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        for arm in tgtw5 tgtonly; do
            L=\$(ls slurm_logs/0015-smoke-\$arm-*.out | tail -1); echo; echo \"== \$L\"
            grep -h -i -E 'traceback|error|nan' \$L | head -3
            python experiments/0015-target-loss-ft/check_ft.py ckpts/0015-smoke-\$arm $REL \$arm \$L 2>&1 | grep -v -i warn
        done"
    ;;
launch)
    need_conn
    for n in $RUNS; do
        id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=$n slurm/train.sh --name $n $FT_BASE $(arm_args $n)")
        record "train_$n" "$id"
    done
    ;;
resume)
    need_conn
    n=${2:?usage: resume <run name>}; prev=$(job "train_$n"); dep=
    if queued "$prev"; then dep=--dependency=afterany:$prev; fi
    id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=$n $dep slurm/train.sh --name $n $FT_BASE $(arm_args $n)")
    record "train_$n" "$id"
    ;;
status)
    need_conn
    remote "cd $E; squeue -u \$USER -o '%i %j %T %M %l %S %R' | grep -E 'JOBID|0015'
        for f in \$(ls -t slurm_logs/0015-tgt*-ft-*.out 2>/dev/null | head -4); do echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -v '^\\s*\$' | tail -1 | cut -c1-150; done
        ls ckpts/0015-*/ 2>/dev/null"
    ;;
*)
    sed -n 2,14p "$0"; exit 1 ;;
esac
