#!/usr/bin/env bash
# Experiment 0011: full-validation evaluation on Nibi of the four fine-tunes trained on TamIA.
# The final checkpoints were copied TamIA -> Mac (ckpts/) -> Nibi with matching md5s.
# Run on the Mac after opening the shared SSH connection: ssh -fN nibi
#
#   (shared val preprocessing + GT: done once per cluster by experiments/0009-velocity/eval_0009_nibi.sh preprocess)
#   bash experiments/0011-velocity-ft/eval_0011_nibi.sh eval         # runbook section 9: default + window pi=mean, per run
#   bash experiments/0011-velocity-ft/eval_0011_nibi.sh status       # job states, counts and scores
#
# Nibi allocates single GPUs, so the standard slurm/ scripts run unchanged. It needs --mem on every
# job (the default is 256 MB per CPU) and the GPU type h100 (some nodes only offer MIG slices).
set -euo pipefail
HOST=${HOST:-nibi}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL                  # shared repo: data/, samples/gt_val.pkl, released checkpoint
E=$W/exp-0011-velocity-ft       # this experiment's patched code copy and checkpoints
SB="sbatch --account=def-ajbonner"
SB_GPU="$SB --gpus-per-node=h100:1 --mem=64G"
SB_CPU="$SB --mem=64G"
GT=$M/samples/gt_val.pkl
RUNS="0011-velocity-ft-r1 0011-velocity-ft-r2 0011-control-ft-r1 0011-control-ft-r2"
HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=$HERE/jobs_nibi.txt
PRE_JOBS=$HERE/../0009-velocity/jobs_nibi.txt   # the shared val preprocessing was submitted by 0009's driver

remote() { ssh "$HOST" "bash -lc $(printf %q "$1")"; }
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { { grep "^$1=" "$JOBS" 2>/dev/null || true; } | tail -1 | cut -d= -f2; }
pre_job() { { cat "$PRE_JOBS" "$JOBS" 2>/dev/null || true; } | { grep '^preprocess=' || true; } | tail -1 | cut -d= -f2; }
record() {   # keep only the job ID; refuse anything else
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }

case "${1:-}" in
preprocess)
    echo "The shared val preprocessing is done once per cluster by 0009's driver (job $(pre_job));" \
         "use: bash experiments/0009-velocity/eval_0009_nibi.sh preprocess" >&2; exit 1
    ;;
eval)
    need_conn
    pre=$(pre_job); dep=
    if [ -n "$pre" ] && [ -n "$(remote "squeue -h -j $pre 2>/dev/null")" ]; then dep=--dependency=afterok:$pre; fi
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval slurm_logs
        if [ ! -d TraDiE-policies-tune ]; then
            rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
            (cd TraDiE-policies-tune && git apply --check ../slurm/tradie_tune.patch && git apply ../slurm/tradie_tune.patch) >&2
        fi
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py
        for n in $RUNS; do
            k=\${n#0011-}
            s=\$($SB_GPU --parsable $dep --time=0-04:00 --job-name=0011-eval-sample-\$k \
                --export=ALL,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            a=\$($SB_GPU --parsable --dependency=afterok:\$s --job-name=0011-pol-\$k \
                slurm/policies_array.sh samples/eval/\$n-val.pkl $GT samples/eval/\$n-default)
            m=\$($SB_CPU --parsable --dependency=afterok:\$a --job-name=0011-merge-\$k \
                slurm/merge_eval.sh samples/eval/\$n-default)
            b=\$($SB_GPU --parsable --array=0-3 --dependency=afterok:\$s --job-name=0011-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                slurm/policies_array.sh samples/eval/\$n-val.pkl $GT samples/eval/\$n-pimean)
            m2=\$($SB_CPU --parsable --dependency=afterok:\$b --job-name=0011-mergemean-\$k \
                slurm/merge_eval.sh samples/eval/\$n-pimean)
            echo eval_sample_\$k=\$s; echo eval_pol_\$k=\$a; echo eval_merge_\$k=\$m
            echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m2
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Evaluation submitted (~4 h once running). Then run: bash $0 status"
    ;;
status)
    need_conn
    ids=$(grep -E '^(preprocess|eval_)' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "sacct -j $ids -X -o JobID%16,JobName%24,State%14,Elapsed
        echo; echo '== preprocessing (expect 44097 scenes; GT Scenes: 44097)'
        grep -h -E 'raw files|processed val scenes|Scenes:|Agents:|rror' $M/slurm_logs/nibi-preprocess-val-$(pre_job).out 2>/dev/null
        cd $E
        echo; echo '== sampling (expect Saved 44097 scenes)'; grep -h -E 'Saved|rror' slurm_logs/0011-eval-sample-*.out 2>/dev/null
        echo; echo '== policies task 0 (expect samples=44097 gt=44097 shared=44097)'
        grep -h 'shared=' slurm_logs/0011-pol-*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0011-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,9p "$0"; exit 1 ;;
esac
