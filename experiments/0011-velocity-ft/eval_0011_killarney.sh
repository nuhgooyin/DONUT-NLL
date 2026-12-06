#!/usr/bin/env bash
# Experiment 0011: full-validation evaluation on Killarney (L40S) of the four fine-tunes.
# Run on the Mac after opening the shared SSH connection: ssh -fN killarney
#
#   bash experiments/0011-velocity-ft/eval_0011_killarney.sh setup    # own code copy, checkpoints, TraDiE copies
#   bash experiments/0011-velocity-ft/eval_0011_killarney.sh eval     # runbook section 9: default + window pi=mean
#   bash experiments/0011-velocity-ft/eval_0011_killarney.sh status
#
# Killarney is shared with a teammate under the same login. Everything this script writes is inside
# $E. It only reads $OG (data, ground truth, released checkpoint, through symlinks) and never touches
# $W/DONUT-NLL (the teammate's repo). TraDiE runs from private copies in $E, so even Python caches
# stay inside $E. Killarney has no CPU-only partitions, so merges run as 1-GPU L40S jobs as well.
set -euo pipefail
HOST=${HOST:-killarney}
W=/scratch/nuhgoyin
OG=$W/DONUT-NLL-og              # runbook setup (renamed): read-only data, GT, released checkpoint
E=$W/exp-0011-velocity-ft       # this experiment: the only directory written to
SB="sbatch --account=aip-ajbonner --exclude=kn117"
SB_GPU="$SB --gpus-per-node=l40s:1 --mem=64G"
GT=$OG/samples/gt_val.pkl
CKPT=epoch=2-step=9123.ckpt
RUNS="0011-velocity-ft-r1 0011-velocity-ft-r2 0011-control-ft-r1 0011-control-ft-r2"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs_killarney.txt

remote() { ssh "$HOST" "bash -lc $(printf %q "$1")"; }
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { { grep "^$1=" "$JOBS" 2>/dev/null || true; } | tail -1 | cut -d= -f2; }
record() {   # keep only the job ID; refuse anything else
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }

case "${1:-}" in
setup)
    need_conn
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts" || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store \
          "$REPO/" "$HOST:$E/"
    for n in $RUNS; do
        remote "mkdir -p $E/ckpts/$n"
        rsync -a "$REPO/ckpts/$n/$CKPT" "$HOST:$E/ckpts/$n/"
    done
    remote "set -e; cd $E
        git apply --check patches/velocity_input.patch && git apply patches/velocity_input.patch
        grep -q init_ckpt train_donut_nll.py && echo 'velocity patch applied'
        ln -s $OG/data data
        ln -s $OG/ckpts/donut-nll ckpts/donut-nll
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
        (cd TraDiE-policies-tune && git apply --check ../slurm/tradie_tune.patch && git apply ../slurm/tradie_tune.patch)
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py && echo 'tune patch applied'
        ls -l data ckpts"
    echo "== md5: Mac vs Killarney"
    (cd "$REPO" && for n in $RUNS; do md5 -r "ckpts/$n/$CKPT"; done)
    remote "cd $E && md5sum ckpts/0011-*/$CKPT"
    ;;
eval)
    need_conn
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        P=experiments/0011-velocity-ft/policies_shared.sh
        for n in $RUNS; do
            k=\${n#0011-}; d=samples/eval/\$n-default; t=samples/eval/\$n-pimean
            s=\$($SB_GPU --parsable --time=0-04:00 --job-name=0011k-sample-\$k \
                --export=ALL,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            a=\$($SB_GPU --parsable --array=0-15 --dependency=afterok:\$s --job-name=0011k-pol-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies \$P samples/eval/\$n-val.pkl $GT \$d)
            m=\$($SB_GPU --parsable --dependency=afterok:\$a --job-name=0011k-merge-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$d)
            b=\$($SB_GPU --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$a --job-name=0011k-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$d,CLEANUP_SRC=1 \
                \$P samples/eval/\$n-val.pkl $GT \$t)
            m2=\$($SB_GPU --parsable --dependency=afterok:\$b --job-name=0011k-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo eval_sample_\$k=\$s; echo eval_pol_\$k=\$a; echo eval_merge_\$k=\$m
            echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m2
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Evaluation submitted. Then run: bash $0 status"
    ;;
status)
    need_conn
    ids=$(grep -E '^eval_' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%28,State%14,Elapsed | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; echo '== sampling (expect Saved 44097 scenes)'; grep -h -E 'Saved|rror' slurm_logs/0011k-sample-*.out 2>/dev/null
        echo; echo '== policies task 0 (expect samples=44097 gt=44097 shared=44097)'
        grep -h 'shared=' slurm_logs/0011k-pol-*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0011k-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,7p "$0"; exit 1 ;;
esac
