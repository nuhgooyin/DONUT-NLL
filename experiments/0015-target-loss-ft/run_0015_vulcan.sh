#!/usr/bin/env bash
# Experiment 0015 evaluation on Vulcan L40S, deterministic (DETERMINISTIC=1), seed 0, --road_max_degree 100.
# Run on the Mac after opening the shared SSH connection (ssh -fN vulcan).
#
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh setup                 # own folder, code + stack, TraDiE copies
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh ckpts <name> ...      # Mac ckpts/<name>/epoch=2-step=9123.ckpt -> Vulcan, MD5
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh eval <name> ...       # full val: sample, window pi=mean (16 chunks), merge (H1)
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh dist <name> ...       # report half: sample, default policies, merge (H1)
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh h2 <name> ...         # target NLL records, first 5,000 val scenes
#   bash experiments/0015-target-loss-ft/run_0015_vulcan.sh status | cleanup | gpuh
#
# <name> is a folder in ckpts/ (0015-released links the released checkpoint). Vulcan's login is shared with a
# teammate; everything is written inside $E, and /scratch/nuhgoyin/DONUT-NLL is only read.
set -euo pipefail
HOST=${HOST:-vulcan}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL
E=$W/exp-0015-target-loss-ft
SB="sbatch --account=aip-ajbonner --mem=64G --gpus-per-node=l40s:1 --exclude=rack07-15"
GT=$M/samples/gt_val.pkl
P=experiments/0011-velocity-ft/policies_shared.sh
STACK="velocity_input map_edges sample_seed calib_sampling paired_sampling deterministic_sampling target_loss_weight"
SARGS="--seed 0 --road_max_degree 100"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs_vulcan.txt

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
submit() { while IFS='=' read -r k v; do if [[ "$k" =~ ^(s|p|m|h2)_ ]]; then record "$k" "$v"; fi; done; }

case "${1:-}" in
setup)
    need_conn
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts $E/samples $E/records" \
        || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a -e "ssh -o BatchMode=yes" --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' --exclude bench \
          --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store "$REPO/" "$HOST:$E/"
    remote "set -e; cd $E
        for p in $STACK; do git apply patches/\$p.patch; done
        grep -q target_loss_weight predictors/donut_nll.py && grep -q -- '--deterministic' sample_donut_nll.py \
            && grep -q DETERMINISTIC slurm/sample.sh && echo 'patch stack applied'
        ln -s $M/ckpts/donut-nll ckpts/donut-nll; mkdir ckpts/0015-released; ln -s $M/ckpts/donut-nll/epoch=29-step=228300.ckpt ckpts/0015-released/
        ln -s $M/data data; ln -s $M/samples/tune/data_report data_report
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies-tune/ TraDiE-policies-tune/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-h1/
        (cd TraDiE-policies-h1 && git apply ../patches/tradie_h1_buckets.patch)
        for d in data data_report; do echo \$d \$(ls \$d/waymo/processed/val | wc -l); done; ls -lL ckpts/*/"
    ;;
ckpts)
    need_conn; shift
    for n in "$@"; do
        f="$REPO/ckpts/$n/epoch=2-step=9123.ckpt"; [ -s "$f" ] || { echo "error: no $f" >&2; exit 1; }
        remote "mkdir -p $E/ckpts/$n"
        rsync -a -e "ssh -o BatchMode=yes" "$f" "$HOST:$E/ckpts/$n/"
        a=$(md5 -q "$f"); b=$(remote "md5sum $E/ckpts/$n/epoch=2-step=9123.ckpt" | cut -d' ' -f1)
        [ "$a" = "$b" ] && echo "$n: MD5 match $a" || { echo "error: $n MD5 mismatch" >&2; exit 1; }
    done
    ;;
eval)
    # full validation: deterministic sampling, then window pi=mean over 16 chunks; the merge prints H1 buckets
    need_conn; shift
    for n in "$@"; do
        d=samples/eval/$n
        remote "set -e; cd $E; mkdir -p $d
            s=\$($SB --parsable --time=0-04:00 --job-name=0015v-sample-$n \
                --export=ALL,DATA_ROOT=data,SAVE_DIR=$d,DETERMINISTIC=1,SAMPLE_ARGS='$SARGS' slurm/sample.sh $n)
            p=\$($SB --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$s --job-name=0015v-polmean-$n \
                --export=ALL,CHUNKS=16,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                $P $d/$n-val.pkl $GT $d/pimean)
            m=\$($SB --parsable --time=0-03:00 --dependency=afterok:\$p --job-name=0015v-mergemean-$n \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-h1,H1_BUCKETS=1 slurm/merge_eval.sh $d/pimean)
            echo s_eval_$n=\$s; echo p_eval_$n=\$p; echo m_eval_$n=\$m" | submit
    done
    ;;
dist)
    # report half (0004's split): deterministic sampling, default policies (distance + window pi=last), H1 merge
    need_conn; shift
    for n in "$@"; do
        d=samples/report/$n
        remote "set -e; cd $E; mkdir -p $d
            s=\$($SB --parsable --time=0-03:00 --job-name=0015v-rsample-$n \
                --export=ALL,DATA_ROOT=data_report,SAVE_DIR=$d,DETERMINISTIC=1,SAMPLE_ARGS='$SARGS' slurm/sample.sh $n)
            p=\$($SB --parsable --array=0-15 --time=0-03:00 --dependency=afterok:\$s --job-name=0015v-dist-$n \
                --export=ALL,CHUNKS=16,TRADIE_DIR=$E/TraDiE-policies $P $d/$n-val.pkl $GT $d/default)
            m=\$($SB --parsable --time=0-04:00 --dependency=afterok:\$p --job-name=0015v-distmerge-$n \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-h1,H1_BUCKETS=1 slurm/merge_eval.sh $d/default)
            echo s_dist_$n=\$s; echo p_dist_$n=\$p; echo m_dist_$n=\$m" | submit
    done
    ;;
h2)
    # target position NLL records on the first 5,000 validation scenes (forward passes only, deterministic)
    need_conn; shift
    for n in "$@"; do
        remote "cd $E; id=\$($SB --parsable --time=0-01:30 --job-name=0015v-h2-$n \
            --export=ALL,CKPT=\$(ls ckpts/$n/*.ckpt | head -1),OUT=records/$n.npz experiments/0015-target-loss-ft/h2_records.sh); echo h2_$n=\$id" | submit
    done
    ;;
status)
    need_conn
    ids=$(grep -E '=[0-9]+$' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%14,JobName%36,State%12,Elapsed,NodeList | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Saved|rror' slurm_logs/0015v-*sample-*.out 2>/dev/null | cut -c1-160
        for f in \$(ls slurm_logs/0015v-*merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |^type|^bucket|rror'
        done
        echo; du -sh $E; diskusage_report 2>/dev/null | grep scratch"
    ;;
cleanup)
    # delete each sample file (and its sample chunks) once the merge that scores it COMPLETED
    need_conn
    for key in $(grep -E '^m_(eval|dist)_' "$JOBS" | cut -d= -f1 | sort -u); do
        j=$(job "$key"); kind=${key#m_}; kind=${kind%%_*}; n=${key#m_${kind}_}
        d=samples/eval/$n; [ "$kind" = dist ] && d=samples/report/$n
        remote "cd $E; [ \"\$(sacct -j $j -X -n -o State | head -1 | tr -d ' ')\" = COMPLETED ] || exit 0
            for f in $d/$n-val.pkl $d/*/chunks/chunk[0-9][0-9][0-9].pkl; do [ -e \"\$f\" ] && rm -f \"\$f\" && echo \"deleted \$f\"; done; true"
    done
    ;;
gpuh)
    need_conn
    ids=$(grep -E '=[0-9]+$' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "sacct -j $ids -X -n -P -o ElapsedRaw | awk '{s+=\$1} END {printf \"%.1f L40S GPU-hours\\n\", s/3600}'"
    ;;
*)
    sed -n 2,11p "$0"; exit 1 ;;
esac
