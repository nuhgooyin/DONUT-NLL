#!/usr/bin/env bash
# Experiment 0009: full-validation evaluation on Nibi of the two runs trained on Trillium.
# The final checkpoints were copied Trillium -> Mac (ckpts/) -> Nibi with matching md5s.
# Run on the Mac after opening the shared SSH connection: ssh -fN nibi
#
#   bash experiments/0009-velocity/eval_0009_nibi.sh preprocess   # once per cluster: full val + GT in the shared repo
#   bash experiments/0009-velocity/eval_0009_nibi.sh eval         # runbook section 9: default + window pi=mean, per run
#   bash experiments/0009-velocity/eval_0009_nibi.sh status       # job states, counts and scores
#
# Nibi allocates single GPUs, so the standard slurm/ scripts run unchanged. It needs --mem on every
# job (the default is 256 MB per CPU) and the GPU type h100 (some nodes only offer MIG slices).
set -euo pipefail
HOST=${HOST:-nibi}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL                  # shared repo: data/, samples/gt_val.pkl, released checkpoint
E=$W/exp-0009-velocity          # this experiment's patched code copy and checkpoints
SB="sbatch --account=def-ajbonner"
SB_GPU="$SB --gpus-per-node=h100:1 --mem=64G"
SB_CPU="$SB --mem=64G"
GT=$M/samples/gt_val.pkl
RUNS="0009-velocity-sub040-r1 0009-velocity-sub040-r2"
HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=$HERE/jobs_nibi.txt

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
preprocess)
    need_conn
    id=$(remote "set -e; cd $M; mkdir -p slurm_logs
        n=\$(ls data/waymo/raw/validation | grep -c tfrecord); [ \"\$n\" = 150 ] || { echo \"only \$n of 150 raw files\" >&2; exit 1; }
        $SB_CPU --parsable --cpus-per-task=16 --time=0-02:00 --job-name=nibi-preprocess-val slurm/preprocess_val.sh")
    record preprocess "$id"
    echo "Expect 'processed val scenes: 44097' (about 45 min). 'eval' can be submitted now; it waits for this."
    ;;
eval)
    need_conn
    pre=$(job preprocess); dep=
    if [ -n "$pre" ] && [ -n "$(remote "squeue -h -j $pre 2>/dev/null")" ]; then dep=--dependency=afterok:$pre; fi
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval slurm_logs
        if [ ! -d TraDiE-policies-tune ]; then
            rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
            (cd TraDiE-policies-tune && git apply --check ../slurm/tradie_tune.patch && git apply ../slurm/tradie_tune.patch) >&2
        fi
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py
        for n in $RUNS; do
            k=\${n#0009-velocity-sub040-}
            s=\$($SB_GPU --parsable $dep --time=0-04:00 --job-name=0009-eval-sample-\$k \
                --export=ALL,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            a=\$($SB_GPU --parsable --dependency=afterok:\$s --job-name=0009-pol-\$k \
                slurm/policies_array.sh samples/eval/\$n-val.pkl $GT samples/eval/\$n-default)
            m=\$($SB_CPU --parsable --dependency=afterok:\$a --job-name=0009-merge-\$k \
                slurm/merge_eval.sh samples/eval/\$n-default)
            b=\$($SB_GPU --parsable --array=0-3 --dependency=afterok:\$s --job-name=0009-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                slurm/policies_array.sh samples/eval/\$n-val.pkl $GT samples/eval/\$n-pimean)
            m2=\$($SB_CPU --parsable --dependency=afterok:\$b --job-name=0009-mergemean-\$k \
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
        grep -h -E 'raw files|processed val scenes|Scenes:|Agents:|rror' $M/slurm_logs/nibi-preprocess-val-$(job preprocess).out 2>/dev/null
        cd $E
        echo; echo '== sampling (expect Saved 44097 scenes)'; grep -h -E 'Saved|rror' slurm_logs/0009-eval-sample-*.out 2>/dev/null
        echo; echo '== policies task 0 (expect samples=44097 gt=44097 shared=44097)'
        grep -h 'shared=' slurm_logs/0009-pol*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0009-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,9p "$0"; exit 1 ;;
esac
