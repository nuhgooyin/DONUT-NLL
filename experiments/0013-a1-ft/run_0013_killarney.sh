#!/usr/bin/env bash
# Experiment 0013: lift road attention's neighbour cap (catalogue A1) without nearest-point edges (A2).
# Code: velocity_input.patch (--init_ckpt) + map_edges.patch + sample_seed.patch, only in this folder.
#   Stage 1 (released checkpoint, no training, L40S, window pi=mean):
#     second draw (--seed 1) of default edges and of --road_max_degree 0; --road_max_degree 100 (seed 1);
#     default policies (incl. distance) on 0012's stage 1 no-cap samples.
#   Stage 2: 0011's fine-tune + --road_max_degree $FT_CAP --edge_limit 1 (anchor edges), 2 runs.
#     Control: 0011's control checkpoints sampled with --road_max_degree $FT_CAP at inference.
# Run on the Mac after opening the shared SSH connection (ssh -fN killarney).
#
#   bash experiments/0013-a1-ft/run_0013_killarney.sh setup         # own folder, code + patches, ckpts, subset job
#   bash experiments/0013-a1-ft/run_0013_killarney.sh clean0012     # delete 0012's np0 and stage 2 sample files
#   bash experiments/0013-a1-ft/run_0013_killarney.sh stage1
#   bash experiments/0013-a1-ft/run_0013_killarney.sh smoke         # short 2xH100 fine-tune, FT_CAP=100
#   bash experiments/0013-a1-ft/run_0013_killarney.sh status        # all jobs, scores, disk
#   FT_CAP=100 bash experiments/0013-a1-ft/run_0013_killarney.sh launch     # 2 fine-tunes, 8xH100
#   FT_CAP=100 bash experiments/0013-a1-ft/run_0013_killarney.sh control    # 0011 controls with the cap
#   bash experiments/0013-a1-ft/run_0013_killarney.sh eval          # waits for each run's training job
#   bash experiments/0013-a1-ft/run_0013_killarney.sh resume r1|r2
#   bash experiments/0013-a1-ft/run_0013_killarney.sh cleanup       # delete sample files whose scoring finished
#
# Killarney is shared with a teammate under the same login. Everything is written inside $E, except the
# deletions in 0012's folder that the user asked for (clean0012; 0012's no-cap samples after scoring).
# $OG is only read, $W/DONUT-NLL (the teammate's repo) and exp-0011 are never touched.
set -euo pipefail
HOST=${HOST:-killarney}
W=/scratch/nuhgoyin
OG=$W/DONUT-NLL-og
E=$W/exp-0013-a1-ft
E12=$W/exp-0012-mapedges-ft
EXCLUDE=${EXCLUDE:-kn117,kn144,kn169,kn016}   # kn117 faulty GPU; kn144 broken CVMFS, kn169 3.4x slow (0010); kn016 ~50x slow policies (0013)
SB="sbatch --account=aip-ajbonner --exclude=$EXCLUDE"
SB_L40S="$SB --gpus-per-node=l40s:1 --mem=64G"
NODE_H100x8="--gpus-per-node=h100:8 --ntasks-per-node=8 --cpus-per-task=6 --mem=0"
GT=$OG/samples/gt_val.pkl
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
CTL_CKPT=epoch=2-step=9123.ckpt
P=experiments/0011-velocity-ft/policies_shared.sh
RUNS=${RUNS:-"0013-a1-ft-r1 0013-a1-ft-r2"}
# Stage 1 variants: <model name in ckpts/>=<sample_donut_nll.py arguments, + for spaces>
VARIANTS="0013-released-default=--seed+1 0013-released-cap0=--seed+1+--road_max_degree+0 0013-released-cap100=--seed+1+--road_max_degree+100"
NOCAP12=$E12/samples/stage1/0012-released-cap0-val.pkl    # 0012 stage 1 no-cap samples (seed 0)
FT_CAP=${FT_CAP:-}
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
queued() { [ -n "$1" ] && [ -n "$(remote "squeue -h -j $1 2>/dev/null")" ]; }
need_cap() {
    [[ "$FT_CAP" =~ ^[0-9]+$ ]] || { echo "error: set FT_CAP (100 or 300, from stage 1)" >&2; exit 1; }
    local rec; rec=$(job FT_CAP)
    [ -z "$rec" ] || [ "$rec" = "$FT_CAP" ] || { echo "error: FT_CAP=$rec was already chosen" >&2; exit 1; }
}
ft_args() {   # 0011's fine-tune + the cap and no edge pruning; anchor edges (the default)
    echo "--data_root data_sub040 --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --init_ckpt $REL --road_max_degree $1 --edge_limit 1"
}

case "${1:-}" in
setup)
    need_conn "$HOST"
    [ "$(wc -l < "$REPO/data_manifests/train_shards000-399.txt")" -eq 194613 ] || { echo "error: manifest is not 194,613 scenes" >&2; exit 1; }
    remote "[ ! -e $E ] && mkdir -p $E/slurm_logs $E/ckpts $E/data_manifests" \
        || { echo "error: $E already exists; not touching it" >&2; exit 1; }
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude 'jobs*.txt' --exclude .DS_Store \
          "$REPO/" "$HOST:$E/"
    rsync -a "$REPO/data_manifests/train_shards000-399.txt" "$HOST:$E/data_manifests/"
    # 0011's control checkpoints, from the Mac, under 0013 names (sample files are named after them)
    for r in r1 r2; do
        remote "mkdir -p $E/ckpts/0013-control-ft-$r"
        rsync -a "$REPO/ckpts/0011-control-ft-$r/$CTL_CKPT" "$HOST:$E/ckpts/0013-control-ft-$r/"
    done
    remote "set -e; cd $E
        git apply patches/velocity_input.patch && git apply patches/map_edges.patch && git apply patches/sample_seed.patch
        grep -q road_max_degree predictors/donut_nll.py && grep -q 'seed=args.seed' sample_donut_nll.py \
            && grep -q init_ckpt train_donut_nll.py && echo 'all three patches applied'
        ln -s $OG/ckpts/donut-nll ckpts/donut-nll
        for v in 0013-released-default 0013-released-cap0 0013-released-cap100; do
            mkdir ckpts/\$v && ln -s $OG/$REL ckpts/\$v/; done
        ls -lL ckpts/*/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
        (cd TraDiE-policies-tune && git apply ../slurm/tradie_tune.patch)
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py && echo 'tune patch applied'"
    echo "== md5: 0011 control checkpoints, Mac vs Killarney"
    (cd "$REPO" && md5 -r ckpts/0011-control-ft-r*/$CTL_CKPT)
    remote "cd $E && md5sum ckpts/0013-control-ft-r*/$CTL_CKPT"
    id=$(remote "cd $E && $SB_L40S --parsable --job-name=0013-subset --export=ALL,SRC_ROOT=$OG/data \
        experiments/0010-speedlimit-ft/subset_link.sh")
    record subset "$id"
    ;;
clean0012)
    need_conn "$HOST"
    remote "set -e; cd $E12/samples
        ls -l stage1/0012-released-np0-val.pkl eval/0012-mapedges-ft-r1-val.pkl eval/0012-mapedges-ft-r2-val.pkl
        rm -f stage1/0012-released-np0-val.pkl eval/0012-mapedges-ft-r1-val.pkl eval/0012-mapedges-ft-r2-val.pkl
        echo deleted; du -sh $E12"
    ;;
stage1)
    need_conn "$HOST"
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    ids=$(remote "set -e; cd $E; mkdir -p samples/stage1
        for item in $VARIANTS; do
            n=\${item%%=*}; args=\$(echo \"\${item#*=}\" | tr + ' '); k=\${n#0013-released-}
            t=samples/stage1/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-05:00 --job-name=0013s1-sample-\$k $dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/stage1,SAMPLE_ARGS=\"\$args\" slurm/sample.sh \$n)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$s --job-name=0013s1-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                $P samples/stage1/\$n-val.pkl $GT \$t)
            m=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0013s1-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo s1_sample_\$k=\$s; echo s1_polmean_\$k=\$b; echo s1_mergemean_\$k=\$m
        done
        # default policies (distance + window pi=last) on 0012's no-cap samples
        d=samples/stage1/0012-released-cap0-default
        a=\$($SB_L40S --parsable --array=0-15 --job-name=0013s1-pol-nocap12 \
            --export=ALL,TRADIE_DIR=$E/TraDiE-policies $P $NOCAP12 $GT \$d)
        m=\$($SB_L40S --parsable --dependency=afterok:\$a --job-name=0013s1-merge-nocap12 \
            --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$d)
        echo s1_pol_nocap12=\$a; echo s1_merge_nocap12=\$m")
    while IFS='=' read -r key val; do if [[ "$key" == s1_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    ;;
smoke)
    need_conn "$HOST"
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    t=$(remote "cd $E && rm -rf ckpts/0013-smoke && $SB --parsable --gpus-per-node=h100:2 --ntasks-per-node=2 \
        --cpus-per-task=6 --mem=128G --time=0-00:45 --job-name=0013-smoke $dep slurm/train.sh \
        --name 0013-smoke $(ft_args 100) --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002")
    record smoke_train "$t"
    ;;
launch)
    need_conn "$HOST"; need_cap
    echo "Launching 2 fine-tunes on 8xH100 with --road_max_degree $FT_CAP --edge_limit 1 (anchor edges)"
    for r in r1 r2; do
        id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0013-a1-ft-$r \
            slurm/train.sh --name 0013-a1-ft-$r $(ft_args "$FT_CAP")")
        record "train_$r" "$id"
    done
    [ -n "$(job FT_CAP)" ] || echo "FT_CAP=$FT_CAP" >> "$JOBS"
    ;;
resume)
    need_conn "$HOST"; FT_CAP=$(job FT_CAP); need_cap
    r=${2:?usage: resume r1|r2}; prev=$(job "train_$r"); dep=
    if queued "$prev"; then dep=--dependency=afterany:$prev; fi
    id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0013-a1-ft-$r $dep \
        slurm/train.sh --name 0013-a1-ft-$r $(ft_args "$FT_CAP")")
    record "train_$r" "$id"
    ;;
control)
    # 0011's control checkpoints with the training cap applied at inference (seed 0, like the fine-tunes)
    need_conn "$HOST"; need_cap
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    ids=$(remote "set -e; cd $E; mkdir -p samples/control
        for r in r1 r2; do
            n=0013-control-ft-\$r; t=samples/control/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-05:00 --job-name=0013c-sample-\$r $dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/control,SAMPLE_ARGS='--road_max_degree $FT_CAP' slurm/sample.sh \$n)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$s --job-name=0013c-polmean-\$r \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                $P samples/control/\$n-val.pkl $GT \$t)
            m=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0013c-mergemean-\$r \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo ctl_sample_\$r=\$s; echo ctl_polmean_\$r=\$b; echo ctl_mergemean_\$r=\$m
        done")
    while IFS='=' read -r key val; do if [[ "$key" == ctl_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    [ -n "$(job FT_CAP)" ] || echo "FT_CAP=$FT_CAP" >> "$JOBS"
    ;;
eval)
    need_conn "$HOST"
    PAIRS=
    for n in $RUNS; do
        t=$(job "train_${n##*-}"); dep=none
        if queued "$t"; then dep=$t; fi
        PAIRS="$PAIRS $n:$dep"
    done
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        for item in $PAIRS; do
            n=\${item%%:*}; tr=\${item#*:}; dep=; [ \"\$tr\" = none ] || dep=--dependency=afterok:\$tr
            k=\${n##*-}; d=samples/eval/\$n-default; t=samples/eval/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-05:00 --job-name=0013k-sample-\$k \$dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            a=\$($SB_L40S --parsable --array=0-15 --dependency=afterok:\$s --job-name=0013k-pol-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies $P samples/eval/\$n-val.pkl $GT \$d)
            m=\$($SB_L40S --parsable --dependency=afterok:\$a --job-name=0013k-merge-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$d)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$a --job-name=0013k-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$d,CLEANUP_SRC=1 \
                $P samples/eval/\$n-val.pkl $GT \$t)
            m2=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0013k-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo eval_sample_\$k=\$s; echo eval_pol_\$k=\$a; echo eval_merge_\$k=\$m
            echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m2
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    ;;
status)
    need_conn "$HOST"
    ids=$(grep -E '^(subset|smoke_train|s1_|ctl_|train_|eval_)' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%28,State%14,Elapsed,NodeList | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Overriding|Saved|rror' slurm_logs/0013*-sample-*.out 2>/dev/null
        for f in \$(ls slurm_logs/0013*-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E $E12 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
cleanup)
    # Delete sample files (and the sample chunks split from them) once the scoring that reads them has
    # COMPLETED. 0012's no-cap samples go only after their distance-policy merge.
    need_conn "$HOST"
    del=
    for k in default cap0 cap100; do
        del="$del $(job s1_mergemean_$k):samples/stage1/0013-released-$k-val.pkl,samples/stage1/0013-released-$k-pimean/chunks/chunk[0-9][0-9][0-9].pkl"
    done
    del="$del $(job s1_merge_nocap12):$NOCAP12,samples/stage1/0012-released-cap0-default/chunks/chunk[0-9][0-9][0-9].pkl"
    for r in r1 r2; do
        del="$del $(job ctl_mergemean_$r):samples/control/0013-control-ft-$r-val.pkl,samples/control/0013-control-ft-$r-pimean/chunks/chunk[0-9][0-9][0-9].pkl"
        del="$del $(job eval_mergemean_$r):samples/eval/0013-a1-ft-$r-val.pkl"
    done
    remote "cd $E
        for item in $del; do
            j=\${item%%:*}; [ -n \"\$j\" ] || continue
            st=\$(sacct -j \$j -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
            [ \"\$st\" = COMPLETED ] || continue
            for f in \$(echo \${item#*:} | tr , ' '); do
                for g in \$f; do [ -e \"\$g\" ] && { rm -f \"\$g\"; echo \"deleted \$g (job \$j done)\"; }; done
            done
        done; true"
    ;;
*)
    sed -n 2,22p "$0"; exit 1 ;;
esac
