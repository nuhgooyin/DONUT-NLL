#!/usr/bin/env bash
# Experiment 0012: map connectivity (improvement catalogue A1, A2, A4). patches/map_edges.patch on top of
# velocity_input.patch (for --init_ckpt), only in this experiment's code copy on Killarney.
#   Stage 1: released checkpoint, full validation, window pi=mean only: default edges, --road_max_degree 0,
#            --road_edges nearest_point --road_max_degree 0.
#   Stage 2: 0011's fine-tune + --road_edges nearest_point --road_max_degree $FT_CAP --edge_limit 1, 2 runs;
#            control = 0011's control runs. Evaluated as 0011 (default policies + window pi=mean).
# Run on the Mac after opening the shared SSH connection (ssh -fN killarney).
#
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh setup          # own folder, code + patches, subset job
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh smoke          # runbook section 7 + short fine-tune
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh memcheck       # scene scan + peak memory, 1 H100
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh smoke-status
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh stage1         # 3 inference variants, L40S
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh stage1-status
#   FT_CAP=0 bash experiments/0012-mapedges-ft/run_0012_killarney.sh launch   # 2 fine-tunes on 8xH100
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh resume r1|r2
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh status
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh eval           # waits for each run's training job
#   bash experiments/0012-mapedges-ft/run_0012_killarney.sh eval-status
#
# Killarney is shared with a teammate under the same login. Everything is written inside $E. $OG is
# only read (data, ground truth, released checkpoint; via symlinks), $W/DONUT-NLL (the teammate's repo)
# is never touched, and TraDiE runs from private copies inside $E.
set -euo pipefail
HOST=${HOST:-killarney}
W=/scratch/nuhgoyin
OG=$W/DONUT-NLL-og
E=$W/exp-0012-mapedges-ft
EXCLUDE=${EXCLUDE:-kn117,kn144,kn169}   # kn117 faulty GPU; kn144 broken CVMFS, kn169 3.4x slow (0010)
SB="sbatch --account=aip-ajbonner --exclude=$EXCLUDE"
SB_L40S="$SB --gpus-per-node=l40s:1 --mem=64G"
NODE_H100x8="--gpus-per-node=h100:8 --ntasks-per-node=8 --cpus-per-task=6 --mem=0"
GT=$OG/samples/gt_val.pkl
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
RUNS=${RUNS:-"0012-mapedges-ft-r1 0012-mapedges-ft-r2"}   # override to act on one run
# Stage 1 variants: <model name in ckpts/>=<sample_donut_nll.py overrides, + for spaces>
VARIANTS="0012-released-default= 0012-released-cap0=--road_max_degree+0 0012-released-np0=--road_edges+nearest_point+--road_max_degree+0"
FT_CAP=${FT_CAP:-0}                     # --road_max_degree for the fine-tunes (memcheck decides 0 or 300)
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

# 0011's fine-tune (lr 5e-5 over 3 epochs, released settings, effective batch 64) on the same 40%
# subset, with the new road edges and no edge pruning (--edge_limit 1 instead of 0.997).
FT_ARGS="--data_root data_sub040 --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --init_ckpt $REL \
 --road_edges nearest_point --road_max_degree $FT_CAP --edge_limit 1"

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
    remote "set -e; cd $E
        git apply patches/velocity_input.patch && git apply patches/map_edges.patch
        grep -q road_max_degree predictors/donut_nll.py && grep -q road_max_degree sample_donut_nll.py \
            && grep -q init_ckpt train_donut_nll.py && echo 'both patches applied'
        ln -s $OG/ckpts/donut-nll ckpts/donut-nll
        for v in 0012-released-default 0012-released-cap0 0012-released-np0; do
            mkdir ckpts/\$v && ln -s $OG/$REL ckpts/\$v/; done
        ls -lL ckpts/*/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies/
        rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
        (cd TraDiE-policies-tune && git apply ../slurm/tradie_tune.patch)
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py && echo 'tune patch applied'"
    # data_sub040: symlinks to the processed scenes of shards 0-399 inside $OG, plus a val link.
    # Killarney has no CPU-only partitions, so this runs as a short 1-GPU L40S job.
    id=$(remote "cd $E && $SB_L40S --parsable --export=ALL,SRC_ROOT=$OG/data \
        experiments/0012-mapedges-ft/subset_link.sh")
    record subset "$id"
    ;;
smoke)
    need_conn "$HOST"
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    # 1) Runbook section 7 on this code copy with the released checkpoint and default flags.
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $OG/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        T=--export=ALL,TRADIE_DIR=$E/TraDiE-policies
        p=\$($SB_L40S --parsable --cpus-per-task=4 --time=0-00:30 --job-name=0012-smoke-preprocess \
            \$T,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl \
            slurm/preprocess_val.sh)
        s=\$($SB_L40S --parsable --dependency=afterok:\$p --time=0-00:30 --job-name=0012-smoke-sample \
            \$T,DATA_ROOT=smoke/data,SAVE_DIR=smoke slurm/sample.sh donut-nll)
        e=\$($SB_L40S --parsable --dependency=afterok:\$s --time=0-00:45 --job-name=0012-smoke-eval \
            \$T slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    # 2) A short fine-tune with the new edges on 2 H100s (tests DDP and the data path).
    t=$(remote "cd $E && rm -rf ckpts/0012-smoke && $SB --parsable --gpus-per-node=h100:2 --ntasks-per-node=2 \
        --cpus-per-task=6 --mem=128G --time=0-00:45 --job-name=0012-smoke $dep slurm/train.sh \
        --name 0012-smoke $FT_ARGS --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002")
    record smoke_train "$t"
    echo "Smoke tests submitted. Then run: bash $0 smoke-status"
    ;;
memcheck)
    need_conn "$HOST"
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    id=$(remote "cd $E && $SB --parsable --gpus-per-node=h100:1 --cpus-per-task=16 --mem=128G $dep \
        --export=ALL,BATCHES=${BATCHES:-worst} experiments/0012-mapedges-ft/mem_check.sh")
    record "memcheck${BATCHES:+_$BATCHES}" "$id"
    ;;
smoke-status)
    need_conn "$HOST"
    ids=$(for k in subset smoke_preprocess smoke_sample smoke_eval smoke_train memcheck; do job $k; done | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID,JobName%24,State%14,Elapsed,NodeList
        echo; echo '== subset (expect manifest IDs 194613, broken 0, missing 0)'
        grep -h -E 'manifest IDs|symlinks|missing from|val ->' slurm_logs/0012-subset-$(job subset).out 2>/dev/null
        echo; echo '== preprocess (expect: processed val scenes: 286, Scenes: 286, Agents: 9842)'
        grep -h -E 'processed val scenes|Scenes:|Agents:' slurm_logs/*-$(job smoke_preprocess).out 2>/dev/null
        echo; echo '== sample (expect: Saved 286 scenes / 1268 agents)'
        grep -h -E 'Saved|rror' slurm_logs/*-$(job smoke_sample).out 2>/dev/null
        echo; echo '== scores (naive 0.478-0.495 / 0.448-0.465 / 0.145-0.155 / 1.225-1.245; window 0.55-0.61 / 0.54-0.60 / 0.055-0.095; fde_adam 0.88-0.94)'
        tr '\\r' '\\n' < slurm_logs/0012-smoke-eval-$(job smoke_eval).out 2>/dev/null | grep -E '^===|^(soft_map|map|min_fde|miss_rate) '
        echo; echo '== fine-tune smoke (expect no Traceback/error/NaN, an Initialized from line, PASS)'
        L=slurm_logs/0012-smoke-$(job smoke_train).out; ls -l \$L; grep -h -i -E 'traceback|error|nan' \$L | head -5
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        python experiments/0012-mapedges-ft/check_ft.py ckpts/0012-smoke $REL \$L
        echo; echo '== memory check'
        grep -h -E 'GPU:|scenes; agents|worst by|setting|rror|OOM' slurm_logs/0012-memcheck-$(job memcheck).out 2>/dev/null"
    ;;
stage1)
    need_conn "$HOST"
    sub=$(job subset); dep=; if queued "$sub"; then dep=--dependency=afterok:$sub; fi
    # Sampling (3,000 per agent), then window pi=mean over 16 chunks. The default-edges variant also
    # gets the window policy with the default confidence (pi=last), reusing its chunks: the released
    # model's same-cluster reference for 0011 (catalogue H9). No distance policy in this stage.
    ids=$(remote "set -e; cd $E; mkdir -p samples/stage1
        P=experiments/0011-velocity-ft/policies_shared.sh
        for item in $VARIANTS; do
            n=\${item%%=*}; args=\$(echo \"\${item#*=}\" | tr + ' '); k=\${n#0012-released-}
            t=samples/stage1/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-05:00 --job-name=0012s1-sample-\$k $dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/stage1,SAMPLE_ARGS=\"\$args\" slurm/sample.sh \$n)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$s --job-name=0012s1-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles \
                \$P samples/stage1/\$n-val.pkl $GT \$t)
            m=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0012s1-mergemean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$t)
            echo s1_sample_\$k=\$s; echo s1_polmean_\$k=\$b; echo s1_mergemean_\$k=\$m
            if [ \$k = default ]; then
                l=samples/stage1/\$n-pilast
                c=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$b --job-name=0012s1-pollast-\$k \
                    --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=last,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$t \
                    \$P samples/stage1/\$n-val.pkl $GT \$l)
                m2=\$($SB_L40S --parsable --dependency=afterok:\$c --job-name=0012s1-mergelast-\$k \
                    --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$l)
                echo s1_pollast_\$k=\$c; echo s1_mergelast_\$k=\$m2
            fi
        done")
    while IFS='=' read -r key val; do if [[ "$key" == s1_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Stage 1 submitted. Then run: bash $0 stage1-status"
    ;;
stage1-status)
    need_conn "$HOST"
    ids=$(grep -E '^s1_' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%28,State%14,Elapsed,NodeList | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Overriding|Saved|rror' slurm_logs/0012s1-sample-*.out 2>/dev/null
        grep -h 'shared=' slurm_logs/0012s1-pol*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0012s1-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
launch)
    need_conn "$HOST"
    [[ "$FT_CAP" =~ ^[0-9]+$ ]] || { echo "error: FT_CAP must be a number" >&2; exit 1; }
    echo "Launching 2 fine-tunes on 8xH100 with --road_max_degree $FT_CAP"
    for r in r1 r2; do
        id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0012-mapedges-ft-$r \
            slurm/train.sh --name 0012-mapedges-ft-$r $FT_ARGS")
        record "train_$r" "$id"
    done
    echo "FT_CAP=$FT_CAP" >> "$JOBS"
    echo "Launched. A run that hits its time limit resumes if you resubmit the same command (resume r1|r2)."
    ;;
resume)
    # Resubmit one run's training with the same command (it resumes from the newest checkpoint in
    # ckpts/<name>/), starting after the current job ends if it is still queued or running.
    need_conn "$HOST"
    r=${2:?usage: resume r1|r2}; prev=$(job "train_$r"); dep=
    FT_CAP_REC=$(job FT_CAP); [ "${FT_CAP_REC:-$FT_CAP}" = "$FT_CAP" ] || { echo "error: launched with FT_CAP=$FT_CAP_REC" >&2; exit 1; }
    if queued "$prev"; then dep=--dependency=afterany:$prev; fi
    id=$(remote "cd $E && $SB --parsable $NODE_H100x8 --time=0-08:00 --job-name=0012-mapedges-ft-$r $dep \
        slurm/train.sh --name 0012-mapedges-ft-$r $FT_ARGS")
    record "train_$r" "$id"
    ;;
status)
    need_conn "$HOST"
    remote "cd $E; squeue -u \$USER -o '%i %j %T %M %l %R' | grep -E 'JOBID|0012'
        for f in \$(ls -t slurm_logs/0012-mapedges-ft-*.out 2>/dev/null | head -2); do echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -v '^\\s*\$' | tail -3 | cut -c1-160; done
        ls ckpts/0012-mapedges-ft-r*/ 2>/dev/null"
    ;;
eval)
    need_conn "$HOST"
    # As 0010/0011: sampling, default policies (16 chunks), window pi=mean reusing those chunks. Each
    # run's sampling waits for that run's training job (if still queued or running) to succeed.
    PAIRS=
    for n in $RUNS; do
        t=$(job "train_${n##*-}"); dep=none
        if queued "$t"; then dep=$t; fi
        PAIRS="$PAIRS $n:$dep"
    done
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        P=experiments/0011-velocity-ft/policies_shared.sh
        for item in $PAIRS; do
            n=\${item%%:*}; tr=\${item#*:}; dep=; [ \"\$tr\" = none ] || dep=--dependency=afterok:\$tr
            k=\${n#0012-}; d=samples/eval/\$n-default; t=samples/eval/\$n-pimean
            s=\$($SB_L40S --parsable --time=0-05:00 --job-name=0012k-sample-\$k \$dep \
                --export=ALL,DATA_ROOT=data_sub040,SAVE_DIR=samples/eval slurm/sample.sh \$n)
            a=\$($SB_L40S --parsable --array=0-15 --dependency=afterok:\$s --job-name=0012k-pol-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies \$P samples/eval/\$n-val.pkl $GT \$d)
            m=\$($SB_L40S --parsable --dependency=afterok:\$a --job-name=0012k-merge-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies slurm/merge_eval.sh \$d)
            b=\$($SB_L40S --parsable --array=0-15 --time=0-02:00 --dependency=afterok:\$a --job-name=0012k-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$d,CLEANUP_SRC=1 \
                \$P samples/eval/\$n-val.pkl $GT \$t)
            m2=\$($SB_L40S --parsable --dependency=afterok:\$b --job-name=0012k-mergemean-\$k \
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
        sacct -j $ids -X -o JobID%16,JobName%28,State%14,Elapsed,NodeList | grep -v -E '^ +[0-9]+_[0-9]+ .*COMPLETED'
        echo; grep -h -E 'Saved|rror' slurm_logs/0012k-sample-*.out 2>/dev/null
        grep -h 'shared=' slurm_logs/0012k-pol-*_0.out 2>/dev/null
        for f in \$(ls slurm_logs/0012k-merge*.out 2>/dev/null); do
            echo; echo \"== \$f\"; tr '\\r' '\\n' < \$f | grep -E 'chunks,|^===|^(soft_map|map|min_fde|miss_rate) |rror'
        done
        echo; du -sh $E 2>/dev/null; diskusage_report 2>/dev/null | grep scratch"
    ;;
*)
    sed -n 2,21p "$0"; exit 1 ;;
esac
