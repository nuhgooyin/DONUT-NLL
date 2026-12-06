#!/usr/bin/env bash
# Experiment 0009: window pi=mean scoring on Vulcan (L40S), as for 0008 (runbook section 9). The default
# policies were scored on Nibi (eval_0009_nibi.sh); pi=mean moved here because Nibi's queue was ~2 days.
# Run on the Mac after opening the shared SSH connection: ssh -fN vulcan
#
#   bash experiments/0009-velocity/eval_0009_vulcan.sh setup    # own folder, patched code, checkpoints, TraDiE copies
#   bash experiments/0009-velocity/eval_0009_vulcan.sh eval     # sample r1, r2; pi=mean policies (4 chunks); merge
#   bash experiments/0009-velocity/eval_0009_vulcan.sh status
#
# Vulcan's login is shared with a teammate whose scripts (/scratch/nuhgoyin/collisions) read files in $M,
# including samples/eval. Everything here is written inside $E; $M is only read (data, ground truth).
set -euo pipefail
HOST=${HOST:-vulcan}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL                   # runbook setup: read-only data and ground truth
E=$W/exp-0009-velocity           # this evaluation: the only directory written to
SB="sbatch --account=aip-ajbonner --mem=64G --gpus-per-node=l40s:1 --exclude=rack07-15"
GT=$M/samples/gt_val.pkl
CKPT=epoch=9-step=30410.ckpt
RUNS="0009-velocity-sub040-r1 0009-velocity-sub040-r2"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs_vulcan.txt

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
        git apply patches/velocity_input.patch && grep -q velocity_input predictors/donut_nll.py && echo 'velocity patch applied'
        ln -s $M/data data
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
        (cd TraDiE-policies-tune && git apply ../slurm/tradie_tune.patch)
        cmp TraDiE-policies-tune/apply_policies.py $W/TraDiE-policies-tune/apply_policies.py && echo 'tune copy identical to the one 0008 used'
        ls -l data ckpts"
    echo "== md5: Mac vs Vulcan"
    (cd "$REPO" && for n in $RUNS; do md5 -r "ckpts/$n/$CKPT"; done)
    remote "cd $E && md5sum ckpts/0009-*/$CKPT"
    ;;
eval)
    need_conn
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        for n in $RUNS; do
            k=\${n#0009-velocity-sub040-}; t=samples/eval/\$n-pimean
            s=\$($SB --parsable --time=0-04:00 --job-name=0009v-sample-\$k \
                --export=ALL,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            b=\$($SB --parsable --array=0-3 --dependency=afterok:\$s --job-name=0009v-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                slurm/policies_array.sh samples/eval/\$n-val.pkl $GT \$t)
            m=\$($SB --parsable --dependency=afterok:\$b --job-name=0009v-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo eval_sample_\$k=\$s; echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Submitted. Then run: bash $0 status"
    ;;
status)
    need_conn
    ids=$(grep -E '^eval_' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%24,State%14,Elapsed
        echo; echo '== sampling (expect Saved 44097 scenes)'; grep -h -E 'Saved|rror' slurm_logs/0009v-sample-*.out 2>/dev/null
        echo; echo '== policies task 0 (expect samples=44097 gt=44097 shared=44097)'; grep -h 'shared=' slurm_logs/0009v-polmean-*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0009v-mergemean-*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,9p "$0"; exit 1 ;;
esac
