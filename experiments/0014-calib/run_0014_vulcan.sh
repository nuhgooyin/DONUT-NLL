#!/usr/bin/env bash
# Experiment 0014: recalibrate the predicted distribution before sampling (catalogue E1-E4). No training.
# Code: velocity_input + map_edges + sample_seed (0013's stack) + calib_sampling.patch, only in $E.
# Everything runs on Vulcan L40S. Run on the Mac after opening the shared SSH connection (ssh -fN vulcan).
#
#   bash experiments/0014-calib/run_0014_vulcan.sh setup            # own folder, code + patches, links, TraDiE copies
#   bash experiments/0014-calib/run_0014_vulcan.sh smoke            # runbook section 7 with the patched code
#   bash experiments/0014-calib/run_0014_vulcan.sh records          # forward passes: default edges and cap 100
#   bash experiments/0014-calib/run_0014_vulcan.sh pull-records     # records -> Mac (fit there with calib_fit.py)
#   bash experiments/0014-calib/run_0014_vulcan.sh push-calib       # experiments/0014-calib/calib/*.json -> Vulcan
#   VARIANTS="default E1 E1E2 E1E2E3" bash ... screen               # screen quarter, seed 0, window pi=mean
#   VARIANTS="E1E2:vm" bash ... screen                              # <form>:vm = that form + von Mises headings
#   BEST=E1E2 bash ... confirm                                      # report half: default + BEST, both edges, seeds 0, 1
#   BEST=E1E2 bash ... distance                                     # default policies on report half, cap 100, seed 0
#   bash ... status | cleanup | gpuh
#
# Paired (after the first screen showed GPU forward passes are not reproducible): one forward pass per
# job, every variant drawn from the same outputs and random numbers (patches/paired_sampling.patch).
#   bash ... paired-patch                                            # apply paired_sampling.patch in $E
#   bash ... pscreen                                                 # screen quarter, default edges, seed 0: 7 variants
#   VARIANT=E1 POL=pimean CHUNKS=4 TAG=pscreen bash ... score       # score one variant's samples
#   BEST=E1E2 bash ... pconfirm                                      # report half: default + BEST, both edges, seeds 0, 1
#   KEEP="pscreen/default pscreen/E1E2E3" bash ... pcleanup         # delete scored paired samples (except KEEP)
#   bash ... drop <tag>/<variant>                                    # delete one unscored paired sample file
#
# A variant <form> uses calib/<edges>_<form>.json (fitted for that edge setting); "default" has no --calib.
# Vulcan's login is shared with a teammate whose scripts read $M; everything here is written inside $E.
set -euo pipefail
HOST=${HOST:-vulcan}
W=/scratch/nuhgoyin
M=$W/DONUT-NLL                   # read only: data, 0004's split data roots, released checkpoint, ground truth
E=$W/exp-0014-calib
SB="sbatch --account=aip-ajbonner --mem=64G --gpus-per-node=l40s:1 --exclude=rack07-15"
GT=$M/samples/gt_val.pkl
P=experiments/0011-velocity-ft/policies_shared.sh
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs.txt

remote() { ssh -o BatchMode=yes "$HOST" "bash -lc $(printf %q "$1")"; }   # BatchMode: never fall back to an interactive login
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { { grep "^$1=" "$JOBS" 2>/dev/null || true; } | tail -1 | cut -d= -f2; }
record() {
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }
# sample_donut_nll.py arguments for <edges> <variant> <seed>
sample_args() {
    local edges=$1 v=$2 seed=$3 form=${2%:vm} a="--seed $3"
    [ "$edges" = cap100 ] && a="$a --road_max_degree 100"
    [ "$form" = default ] || a="$a --calib calib/${edges}_${form}.json"
    [[ "$v" == *:vm ]] && a="$a --sample_heading vonmises"
    echo "$a"
}
# submit sample -> policies -> merge for one run; prints key=jobid lines
#   run <tag> <data_root> <edges> <variant> <seed> <chunks> <policies: pimean|default>
run() {
    local tag=$1 root=$2 edges=$3 v=$4 seed=$5 n=$6 pol=$7
    local d=samples/$tag args; args=$(sample_args "$edges" "$v" "$seed")
    local tradie="TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles"
    [ "$pol" = default ] && tradie="TRADIE_DIR=$E/TraDiE-policies"
    remote "set -e; cd $E; mkdir -p $d
        s=\$($SB --parsable --time=0-02:30 --job-name=0014-sample-$tag \
            --export=ALL,DATA_ROOT=$root,SAVE_DIR=$d,SAMPLE_ARGS='$args' slurm/sample.sh donut-nll)
        a=\$($SB --parsable --array=0-$((n - 1)) --time=0-03:00 --dependency=afterok:\$s --job-name=0014-pol-$tag \
            --export=ALL,CHUNKS=$n,$tradie $P $d/donut-nll-val.pkl $GT $d/$pol)
        m=\$($SB --parsable --dependency=afterok:\$a --job-name=0014-merge-$tag \
            --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh $d/$pol)
        echo sample_$tag=\$s; echo pol_$tag=\$a; echo merge_$tag=\$m"
}
submit() { while IFS='=' read -r k v; do if [[ "$k" =~ ^(sample|pol|merge)_ ]]; then record "$k" "$v"; fi; done; }

# variants JSON for <edges> and a list of variants (<form> or <form>:vm), written into $E/calib/
variants_json() {
    local edges=$1; shift; local out="{" sep=""
    for v in "$@"; do
        local form=${v%:vm} c=null h=mean
        [ "$form" = default ] || c="\"calib/${edges}_${form}.json\""
        [[ "$v" == *:vm ]] && h=vonmises
        out="$out$sep\"$v\": {\"calib\": $c, \"heading\": \"$h\"}"; sep=", "
    done
    echo "$out}"
}
# one paired sampling job: psample <tag> <data_root> <edges> <seed> <variants...>
psample() {
    local tag=$1 root=$2 edges=$3 seed=$4; shift 4
    local a="--seed $seed --variants calib/variants_$tag.json"
    [ "$edges" = cap100 ] && a="$a --road_max_degree 100"
    local js; js=$(variants_json "$edges" "$@")
    remote "set -e; cd $E; mkdir -p samples/$tag; printf '%s\n' '$js' > calib/variants_$tag.json
        s=\$($SB --parsable --mem=96G --time=0-04:00 --job-name=0014-psample-$tag \
            --export=ALL,DATA_ROOT=$root,SAVE_DIR=samples/$tag,SAMPLE_ARGS='$a' slurm/sample.sh donut-nll)
        echo psample_$tag=\$s"
}

case "${1:-}" in
paired-patch)
    need_conn
    rsync -a "$REPO/patches/paired_sampling.patch" "$HOST:$E/patches/"
    rsync -a "$HERE/" "$HOST:$E/experiments/0014-calib/" --exclude jobs.txt --exclude fit
    remote "cd $E && git apply patches/paired_sampling.patch && grep -c sample_t_paired distributions/trajectory_distribution.py sample_donut_nll.py"
    ;;
pscreen)
    need_conn
    psample pscreen data_screen default 0 default E1 E1E2 E1E2E3 E1:vm E1E2:vm E1E2E3:vm \
        | while IFS='=' read -r k v; do if [[ "$k" == psample_* ]]; then record "$k" "$v"; fi; done
    ;;
pconfirm)
    need_conn
    for edges in default cap100; do for seed in 0 1; do
        psample "pconfirm-$edges-s$seed" data_report "$edges" "$seed" default "${BEST:?set BEST}" \
            | while IFS='=' read -r k v; do if [[ "$k" == psample_* ]]; then record "$k" "$v"; fi; done
    done; done
    ;;
score)
    # policies + merge on one paired variant's samples: TAG, VARIANT, POL (pimean | default), CHUNKS
    need_conn
    tag=${TAG:?}; v=${VARIANT:?}; pol=${POL:-pimean}; n=${CHUNKS:-4}
    d=samples/$tag/${v/:/-}; key="${tag}__${v/:/-}__$pol"
    dep=$(job "psample_$tag"); depopt=
    [ -n "$dep" ] && [ -n "$(remote "squeue -h -j $dep 2>/dev/null")" ] && depopt="--dependency=afterok:$dep"
    tradie="TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles"
    mt="TRADIE_DIR=$E/TraDiE-policies"
    [ "$pol" = default ] && { tradie="TRADIE_DIR=$E/TraDiE-policies"; mt="TRADIE_DIR=$E/TraDiE-policies-h1,H1_BUCKETS=1"; }
    ids=$(remote "set -e; cd $E
        a=\$($SB --parsable --array=0-$((n - 1)) --time=0-03:00 $depopt --job-name=0014-ppol-$key \
            --export=ALL,CHUNKS=$n,$tradie $P $d/donut-nll-val.pkl $GT $d/$pol)
        m=\$($SB --parsable --dependency=afterok:\$a --job-name=0014-pmerge-$key \
            --export=ALL,$mt slurm/merge_eval.sh $d/$pol)
        echo ppol_$key=\$a; echo pmerge_$key=\$m")
    while IFS='=' read -r k val; do if [[ "$k" == p* ]]; then record "$k" "$val"; fi; done <<< "$ids"
    ;;
pcleanup)
    # delete a paired sample file (and its chunks) once every merge scoring it COMPLETED; skip KEEP
    need_conn
    for key in $(grep -E '^pmerge_' "$JOBS" | cut -d= -f1 | sed 's/^pmerge_//' | sed 's/__[a-z]*$//' | sort -u); do
        tag=${key%%__*}; v=${key#*__}
        [[ " ${KEEP:-} " == *" $tag/$v "* ]] && continue
        ids=$(grep -E "^pmerge_${tag}__${v}__" "$JOBS" | cut -d= -f2 | tr '\n' ' ')
        remote "cd $E; ok=1; for j in $ids; do [ \"\$(sacct -j \$j -X -n -o State | head -1 | tr -d ' ')\" = COMPLETED ] || ok=0; done
            if [ \$ok = 1 ]; then for f in samples/$tag/$v/donut-nll-val.pkl samples/$tag/$v/*/chunks/chunk[0-9][0-9][0-9].pkl; do
                [ -e \"\$f\" ] && rm -f \"\$f\" && echo \"deleted \$f\"; done; fi; true"
    done
    ;;
drop)
    need_conn
    f=samples/${2:?usage: drop <tag>/<variant>}/donut-nll-val.pkl
    remote "cd $E && ls -l $f && rm -f $f && echo deleted $f"
    ;;
setup)
    need_conn
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts $E/calib $E/records" \
        || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store \
          "$REPO/" "$HOST:$E/"
    remote "set -e; cd $E
        for p in velocity_input map_edges sample_seed calib_sampling; do git apply patches/\$p.patch; done
        grep -q sample_heading sample_donut_nll.py && grep -q 'seed=args.seed' sample_donut_nll.py \
            && grep -q road_max_degree predictors/donut_nll.py && echo 'all four patches applied'
        ln -s $M/ckpts/donut-nll ckpts/donut-nll
        ln -s $M/data data
        ln -s $M/samples/tune/data_screen data_screen
        ln -s $M/samples/tune/data_report data_report
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies-tune/ TraDiE-policies-tune/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-h1/
        (cd TraDiE-policies-h1 && git apply ../patches/tradie_h1_buckets.patch) && echo 'h1 patch applied'
        for d in data data_screen data_report; do echo \$d \$(ls \$d/waymo/processed/val | wc -l); done
        ls -lL ckpts/donut-nll"
    ;;
smoke)
    need_conn
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $M/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        T=--export=ALL,TRADIE_DIR=$E/TraDiE-policies
        p=\$($SB --parsable --cpus-per-task=4 --time=0-00:30 --job-name=0014-smoke-preprocess \
            \$T,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl slurm/preprocess_val.sh)
        s=\$($SB --parsable --dependency=afterok:\$p --time=0-00:30 --job-name=0014-smoke-sample \
            \$T,DATA_ROOT=smoke/data,SAVE_DIR=smoke slurm/sample.sh donut-nll)
        e=\$($SB --parsable --dependency=afterok:\$s --time=0-00:45 --job-name=0014-smoke-eval \
            \$T slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    ;;
records)
    need_conn
    ids=$(remote "cd $E
        a=\$($SB --parsable --job-name=0014-records-default experiments/0014-calib/records.sh records/default.npz)
        b=\$($SB --parsable --job-name=0014-records-cap100 experiments/0014-calib/records.sh records/cap100.npz --road_max_degree 100)
        echo records_default=\$a; echo records_cap100=\$b")
    while IFS='=' read -r k v; do if [[ "$k" == records_* ]]; then record "$k" "$v"; fi; done <<< "$ids"
    ;;
pull-records)
    need_conn
    mkdir -p "$REPO/data/calib_0014"
    rsync -a "$HOST:$E/records/" "$REPO/data/calib_0014/"
    ls -l "$REPO/data/calib_0014"
    ;;
push-calib)
    need_conn
    rsync -a "$HERE/calib/" "$HOST:$E/calib/"
    remote "ls $E/calib"
    ;;
screen)
    need_conn
    for v in ${VARIANTS:?set VARIANTS}; do
        run "screen-${v/:/-}" data_screen default "$v" 0 4 pimean | submit
    done
    ;;
confirm)
    need_conn
    for edges in default cap100; do for v in default "${BEST:?set BEST}"; do for seed in 0 1; do
        run "report-$edges-${v/:/-}-s$seed" data_report "$edges" "$v" "$seed" 8 pimean | submit
    done; done; done
    ;;
distance)
    # Default policies (distance + window pi=last) on the report-half samples of cap100 seed 0. The
    # confirm runs keep those sample files (cleanup skips them until this is done).
    need_conn
    for v in default "${BEST:?set BEST}"; do
        tag=report-cap100-${v/:/-}-s0; d=samples/$tag; dep=$(job "sample_$tag")
        ids=$(remote "cd $E
            a=\$($SB --parsable --array=0-15 --time=0-03:00 --dependency=afterok:$dep --job-name=0014-dist-$tag \
                --export=ALL,CHUNKS=16,TRADIE_DIR=$E/TraDiE-policies $P $d/donut-nll-val.pkl $GT $d/default)
            m=\$($SB --parsable --dependency=afterok:\$a --job-name=0014-distmerge-$tag \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-h1,H1_BUCKETS=1 slurm/merge_eval.sh $d/default)
            echo dist_$tag=\$a; echo distmerge_$tag=\$m")
        while IFS='=' read -r k val; do if [[ "$k" == dist* ]]; then record "$k" "$val"; fi; done <<< "$ids"
    done
    ;;
h1)
    # Per type x horizon breakdown of the window pi=mean predictions (report half, cap100, seed 0)
    need_conn
    for v in default "${BEST:?set BEST}"; do
        tag=report-cap100-${v/:/-}-s0
        id=$(remote "cd $E && $SB --parsable --job-name=0014-h1-$tag \
            --export=ALL,TRADIE_DIR=$E/TraDiE-policies-h1,H1_BUCKETS=1 slurm/merge_eval.sh samples/$tag/pimean")
        record "h1_$tag" "$id"
    done
    ;;
status)
    need_conn
    ids=$(grep -E '=[0-9]+$' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%14,JobName%40,State%12,Elapsed,NodeList | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Saved|rror' slurm_logs/0014-psample-*.out 2>/dev/null | cut -c1-200
        for f in \$(ls slurm_logs/0014-pmerge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |^type|^bucket|rror'
        done
        echo; du -sh $E; diskusage_report 2>/dev/null | grep scratch"
    ;;
cleanup)
    # Delete each sample file (and its sample chunks) once its merge COMPLETED; the cap100 seed 0
    # report samples wait for their distance merge too.
    need_conn
    tags=$(grep -E '^merge_' "$JOBS" | cut -d= -f1 | sed 's/^merge_//' | sort -u)
    for tag in $tags; do
        need="$(job "merge_$tag")"
        [[ "$tag" == report-cap100-*-s0 ]] && need="$need $(job "distmerge_$tag")"
        [[ "$tag" == report-cap100-*-s0 ]] && [ -z "$(job "distmerge_$tag")" ] && continue
        remote "cd $E; ok=1
            for j in $need; do [ \"\$(sacct -j \$j -X -n -o State | head -1 | tr -d ' ')\" = COMPLETED ] || ok=0; done
            if [ \$ok = 1 ]; then for f in samples/$tag/donut-nll-val.pkl samples/$tag/*/chunks/chunk[0-9][0-9][0-9].pkl; do
                [ -e \"\$f\" ] && rm -f \"\$f\" && echo \"deleted \$f\"; done; fi; true"
    done
    ;;
gpuh)
    # L40S GPU-hours used by this experiment's jobs so far (one GPU per job or array task)
    need_conn
    ids=$(grep -E '=[0-9]+$' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "sacct -j $ids -X -n -P -o ElapsedRaw | awk '{s+=\$1} END {printf \"%.1f L40S GPU-hours\\n\", s/3600}'"
    ;;
*)
    sed -n 2,19p "$0"; exit 1 ;;
esac
