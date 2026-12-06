#!/usr/bin/env bash
# Experiment 0015 training on TamIA 8xH200 (Killarney's 8xH100 nodes were ~24 h out). Run on the Mac after
# opening the shared SSH connection (ssh -fN tamia).
#
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh setup          # own folder, code + patch stack, links
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh smoke          # short fine-tune per arm (4xH100 node)
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh smoke-status
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh launch         # 4 fine-tunes, one 8xH200 node each
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh resume <run>
#   bash experiments/0015-target-loss-ft/run_0015_tamia.sh status
#
# TamIA's `data` is exactly shards 0-399 (194,613 scenes), the training set of 0008-0013. Everything is
# written inside $E; /scratch/n/nuhgoyin/DONUT-NLL is only read (data, released checkpoint).
set -euo pipefail
HOST=${HOST:-tamia}
W=/scratch/n/nuhgoyin
M=$W/DONUT-NLL
E=$W/exp-0015-target-loss-ft
SB="sbatch --account=aip-ajbonner"
NODE_H200x8="--gpus-per-node=h200:8 --ntasks-per-node=8 --cpus-per-task=8 --mem=0"
NODE_H100x4="--gpus-per-node=h100:4 --ntasks-per-node=4 --cpus-per-task=12 --mem=0"
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
STACK="velocity_input map_edges sample_seed calib_sampling paired_sampling deterministic_sampling target_loss_weight"
FT_BASE="--data_root data --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --init_ckpt $REL --road_max_degree 100 --edge_limit 1"
RUNS=${RUNS:-"0015-tgtw5-ft-r1 0015-tgtw5-ft-r2 0015-tgtonly-ft-r1 0015-tgtonly-ft-r2"}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs_tamia.txt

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
arm_flag() { case "$1" in tgtw5) echo "--target_loss_weight 5";; tgtonly) echo "--target_loss_only";; *) echo "unknown arm $1" >&2; exit 1;; esac; }
arm_args() { local r=$1; r=${r#0015-}; arm_flag "${r%%-ft-*}"; }

case "${1:-}" in
setup)
    need_conn
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts" || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a -e "ssh -o BatchMode=yes" --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' --exclude bench \
          --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store "$REPO/" "$HOST:$E/"
    remote "set -e; cd $E
        for p in $STACK; do git apply patches/\$p.patch; done
        grep -q target_loss_weight predictors/donut_nll.py && grep -q road_max_degree predictors/donut_nll.py \
            && ! grep -q full_pl layers/donut_attentions.py && echo 'patch stack applied (without fast edges)'
        ln -s $M/ckpts/donut-nll ckpts/donut-nll; ln -s $M/data data
        ls data/waymo/processed/train | wc -l; ls -lL ckpts/donut-nll"
    ;;
smoke)
    need_conn
    for arm in tgtw5 tgtonly; do
        t=$(remote "cd $E && rm -rf ckpts/0015-smoke-$arm && $SB --parsable $NODE_H100x4 --time=0-00:45 --job-name=0015-smoke-$arm \
            slurm/train.sh --name 0015-smoke-$arm $FT_BASE $(arm_flag $arm) --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002")
        record "smoke_train_$arm" "$t"
    done
    ;;
smoke-status)
    need_conn
    remote "cd $E; sacct -j $(job smoke_train_tgtw5),$(job smoke_train_tgtonly) -X -o JobID,JobName%22,State%12,Elapsed,NodeList
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        for arm in tgtw5 tgtonly; do L=\$(ls slurm_logs/0015-smoke-\$arm-*.out | tail -1); echo; echo \"== \$L\"
            grep -h -i -E 'traceback|error|nan' \$L | head -3
            python experiments/0015-target-loss-ft/check_ft.py ckpts/0015-smoke-\$arm $REL \$arm \$L 2>&1 | grep -v -i warn; done"
    ;;
launch)
    need_conn
    for n in $RUNS; do
        id=$(remote "cd $E && $SB --parsable $NODE_H200x8 --time=0-08:00 --job-name=$n slurm/train.sh --name $n $FT_BASE $(arm_args $n)")
        record "train_$n" "$id"
    done
    ;;
resume)
    need_conn
    n=${2:?usage: resume <run name>}; prev=$(job "train_$n"); dep=
    if queued "$prev"; then dep=--dependency=afterany:$prev; fi
    id=$(remote "cd $E && $SB --parsable $NODE_H200x8 --time=0-08:00 --job-name=$n $dep slurm/train.sh --name $n $FT_BASE $(arm_args $n)")
    record "train_$n" "$id"
    ;;
status)
    need_conn
    remote "cd $E; squeue -u \$USER -o '%i %j %T %M %l %S %R' | grep -E 'JOBID|0015'
        for f in \$(ls -t slurm_logs/0015-tgt*-ft-*.out 2>/dev/null | head -4); do echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -v '^\\s*\$' | tail -1 | cut -c1-150; done
        ls ckpts/0015-*/ 2>/dev/null"
    ;;
*)
    sed -n 2,10p "$0"; exit 1 ;;
esac
