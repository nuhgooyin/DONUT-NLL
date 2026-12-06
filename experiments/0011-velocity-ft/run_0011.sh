#!/usr/bin/env bash
# Experiment 0011: velocity input, fine-tuned from the released model, with a no-velocity control. TamIA.
# Run on the Mac (any directory), after opening the shared SSH connection: ssh -fN tamia
#
#   bash experiments/0011-velocity-ft/run_0011.sh check          # connection, recent jobs, quota, data
#   bash experiments/0011-velocity-ft/run_0011.sh setup          # own code copy + velocity patch
#   bash experiments/0011-velocity-ft/run_0011.sh smoke          # smoke tests (~1 h)
#   bash experiments/0011-velocity-ft/run_0011.sh smoke-status   # results + pass/fail
#   bash experiments/0011-velocity-ft/run_0011.sh launch         # 4 runs: velocity x2, control x2
#   bash experiments/0011-velocity-ft/run_0011.sh status         # queue and the tail of each log
#
# Reads the shared repo's data/ (shards 0-399 on TamIA) and released checkpoint; writes only in $E.
set -euo pipefail
HOST=${HOST:-tamia}
W=/scratch/n/nuhgoyin
M=$W/DONUT-NLL
E=$W/exp-0011-velocity-ft
SB="sbatch --account=aip-ajbonner"
NODE_H200="--gpus-per-node=h200:8 --ntasks-per-node=8 --cpus-per-task=8 --mem=0"     # 0008's training prefix
NODE_H100="--gpus-per-node=h100:4 --ntasks-per-node=4 --cpus-per-task=12 --mem=0"    # whole node, for smoke tests
REL=ckpts/donut-nll/epoch=29-step=228300.ckpt
NODE_EVAL="--gpus-per-node=h100:4 --cpus-per-task=48 --mem=0"      # whole node, 4 jobs side by side
SB_CPU_ARGS="--mem=64G"                                              # runbook SB_CPU (CPU partition)
GT=$M/samples/gt_val.pkl                                             # shared, read-only
EVAL_RUNS="0011-velocity-ft-r1 0011-velocity-ft-r2 0011-control-ft-r1 0011-control-ft-r2"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOBS=$HERE/jobs.txt

remote() { ssh "$HOST" "bash -lc $(printf %q "$1")"; }
need_conn() {
    ssh -O check "$HOST" 2>/dev/null || {
        echo "No shared SSH connection to $HOST. Run 'ssh -fN $HOST' (approve Duo), then rerun." >&2; exit 1; }
}
job() { grep "^$1=" "$JOBS" 2>/dev/null | tail -1 | cut -d= -f2; }
record() {   # keep only the job ID (last line, before any ";cluster"); refuse anything else
    local id; id=$(printf '%s\n' "$2" | tail -1 | cut -d';' -f1 | tr -d '[:space:]')
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "error: '$1' submission returned no job ID: $2" >&2; exit 1; }
    echo "$1=$id" >> "$JOBS"; echo "$1 -> job $id"; }

# Fine-tune: the released model ended at lr ~5e-6 (5e-4 cosine over 32 epochs, stopped at 30).
# Restart at 5e-5 and anneal to 0 over 3 epochs of TamIA's 40% subset; effective batch 64 as always.
# The released model was trained with --edge_limit 0.997 (training-time edge pruning); the repo
# default is 0.9999, so set it explicitly to fine-tune with the released model's settings.
FT_ARGS="--data_root data --batch_size 8 --checkpoint_social --limit_val_batches 0.1 \
 --lr 5e-5 --max_epochs 3 --decay_epochs 3 --edge_limit 0.997 --init_ckpt $REL"

case "${1:-}" in
check)
    need_conn
    remote "echo '== recent jobs'; sacct -u \$USER -S now-3days -X -o JobID,JobName%28,State%20,Elapsed | tail -15
            echo '== queue'; squeue -u \$USER
            echo '== quota (scratch ~500 GiB and ~500K files)'; diskusage_report 2>/dev/null | head -20
            echo '== data and checkpoint'
            ls -d $M/data/waymo/processed/train $M/data/waymo/processed/val $M/data/waymo/raw/validation $M/$REL $W/TraDiE-policies
            echo \"train scenes: \$(ls $M/data/waymo/processed/train | wc -l) (expect 194613)\""
    ;;
setup)
    need_conn
    ssh "$HOST" "mkdir -p $E/slurm_logs"
    rsync -a --exclude '.venv*' --exclude data --exclude 'data_*' --exclude ckpts --exclude csv_logs \
          --exclude slurm_logs --exclude samples --exclude smoke --exclude .git --exclude '__pycache__' \
          --exclude bench --exclude presentation --exclude '*.log' --exclude jobs.txt \
          "$REPO/" "$HOST:$E/"
    remote "set -e; cd $E
            git apply --check patches/velocity_input.patch && git apply patches/velocity_input.patch
            grep -q init_ckpt train_donut_nll.py && echo 'patch applied'
            ln -sfn $M/data data
            mkdir -p ckpts && ln -sfn $M/ckpts/donut-nll ckpts/donut-nll"
    echo "Setup done."
    ;;
smoke)
    need_conn
    # 1) Runbook section 7 on this code copy with the released checkpoint (velocity off).
    out=$(remote "set -e; cd $E; rm -rf smoke && mkdir -p smoke/raw
        ln -s $M/data/waymo/raw/validation/validation.tfrecord-00000-of-00150 smoke/raw/
        p=\$($SB --parsable --mem=64G --cpus-per-task=4 --time=0-00:20 --job-name=0011-smoke-preprocess \
            --export=ALL,RAW_DIR=smoke/raw,PROCESSED_DIR=smoke/data/waymo/processed/val,GT_PATH=smoke/gt_val.pkl \
            slurm/preprocess_val.sh)
        s=\$($SB --parsable --mem=64G --gpus-per-node=h100:4 --dependency=afterok:\$p --time=0-00:20 --job-name=0011-smoke-sample \
            --export=ALL,DATA_ROOT=smoke/data,SAVE_DIR=smoke slurm/sample.sh donut-nll)
        e=\$($SB --parsable --mem=64G --gpus-per-node=h100:4 --dependency=afterok:\$s --time=0-00:30 --job-name=0011-smoke-eval \
            slurm/eval_tradie.sh smoke/donut-nll-val.pkl smoke/gt_val.pkl smoke/preds)
        echo \$p \$s \$e")
    read -r p s e <<< "$(printf '%s\n' "$out" | tail -1)"
    record smoke_preprocess "$p"; record smoke_sample "$s"; record smoke_eval "$e"
    # 2) Short fine-tunes (1 epoch, ~200 batches per GPU group) with and without velocity.
    for v in velocity control; do
        flag=$([ $v = velocity ] && echo "--velocity_input 1" || true)
        t=$(remote "cd $E && rm -rf ckpts/0011-smoke-$v && $SB --parsable $NODE_H100 --time=0-00:45 \
            --job-name=0011-smoke-$v slurm/train.sh --name 0011-smoke-$v $FT_ARGS \
            --max_epochs 1 --limit_train_batches 0.008 --limit_val_batches 0.002 $flag")
        record "smoke_$v" "$t"
    done
    echo "Smoke tests submitted (~1 h). Then run: bash $0 smoke-status"
    ;;
smoke-status)
    need_conn
    ids=$(for k in smoke_preprocess smoke_sample smoke_eval smoke_velocity smoke_control; do job $k; done | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID,JobName%28,State%20,Elapsed
        echo; echo '== preprocess (expect: processed val scenes: 286, Scenes: 286 Agents: 9842)'
        grep -h -E 'processed val scenes|Scenes:|Agents:' slurm_logs/*-$(job smoke_preprocess).out 2>/dev/null
        echo; echo '== sample (expect: Saved 286 scenes / 1268 agents)'
        grep -h 'Saved' slurm_logs/*-$(job smoke_sample).out 2>/dev/null
        echo; echo '== scores (pass ranges: naive soft_map 0.478-0.495 map 0.448-0.465 miss 0.145-0.155 minFDE 1.225-1.245;'
        echo '   mAP_rectangles soft_map 0.55-0.61 map 0.54-0.60 miss 0.055-0.095; fde_adam minFDE 0.88-0.94)'
        tr '\r' '\n' < slurm_logs/0011-smoke-eval-$(job smoke_eval).out 2>/dev/null \
            | grep -E '^===|^(soft_map|map|min_fde|miss_rate) '
        module load StdEnv/2023 python/3.11 scipy-stack >/dev/null 2>&1; source \$HOME/envs/donut/bin/activate
        echo; echo '== fine-tune smoke tests (expect no Traceback/NaN, and PASS for both)'
        L=slurm_logs/0011-smoke-velocity-$(job smoke_velocity).out
        ls -l \$L; grep -h -i -E 'traceback|error|nan' \$L | head -5
        python experiments/0011-velocity-ft/check_ft.py ckpts/0011-smoke-velocity $REL 1 \$L
        L=slurm_logs/0011-smoke-control-$(job smoke_control).out
        echo; ls -l \$L; grep -h -i -E 'traceback|error|nan' \$L | head -5
        python experiments/0011-velocity-ft/check_ft.py ckpts/0011-smoke-control $REL 0 \$L"
    ;;
launch)
    need_conn
    read -r -p "Smoke tests checked and passing? Launching 4 x ~3 h runs on 8xH200. [y/N] " ok
    [ "$ok" = y ] || { echo "Not launched."; exit 1; }
    for r in r1 r2; do
        id=$(remote "cd $E && $SB --parsable $NODE_H200 --job-name=0011-velocity-ft-$r slurm/train.sh \
            --name 0011-velocity-ft-$r $FT_ARGS --velocity_input 1")
        record "train_velocity_$r" "$id"
        id=$(remote "cd $E && $SB --parsable $NODE_H200 --job-name=0011-control-ft-$r slurm/train.sh \
            --name 0011-control-ft-$r $FT_ARGS")
        record "train_control_$r" "$id"
    done
    echo "Launched."
    ;;
eval)
    # Full validation of each final checkpoint (runbook section 9: default policies + window pi=mean),
    # on TamIA's whole 4xH100 nodes: one node samples all 4 models (1 per GPU); then per model
    # 16 policy chunks as 4 nodes, the pi=mean run reusing those chunks (saves ~44 GB), and CPU merges.
    # EVAL_AFTER=<id>[:<id>...] makes sampling wait until those jobs succeed (e.g. a test chain).
    need_conn
    ids=$(remote "set -e; cd $E; mkdir -p samples/eval
        if [ ! -d TraDiE-policies-tune ]; then
            rsync -a --exclude __pycache__ $W/TraDiE-policies/ TraDiE-policies-tune/
            (cd TraDiE-policies-tune && git apply --check ../slurm/tradie_tune.patch && git apply ../slurm/tradie_tune.patch) >&2
        fi
        grep -q TUNE_PI TraDiE-policies-tune/apply_policies.py
        X=experiments/0011-velocity-ft
        s=\$($SB --parsable $NODE_EVAL ${EVAL_AFTER:+--dependency=afterok:$EVAL_AFTER} --job-name=0011-eval-sample \
            \$X/sample4.sh $EVAL_RUNS)
        echo eval_sample=\$s
        for n in $EVAL_RUNS; do
            k=\${n#0011-}; d=samples/eval/\$n-default; t=samples/eval/\$n-pimean
            a=\$($SB --parsable $NODE_EVAL --array=0-3 --dependency=afterok:\$s --job-name=0011-pol-\$k \
                \$X/policies4.sh samples/eval/\$n-val.pkl $GT \$d)
            m=\$($SB --parsable $SB_CPU_ARGS --dependency=afterok:\$a --job-name=0011-merge-\$k slurm/merge_eval.sh \$d)
            b=\$($SB --parsable $NODE_EVAL --array=0-3 --dependency=afterok:\$a --job-name=0011-polmean-\$k \
                --export=ALL,TRADIE_DIR=$E/TraDiE-policies-tune,TUNE_PI=mean,TUNE_POLICIES=mAP_rectangles,CHUNK_SRC=\$d,CLEANUP_SRC=1 \
                \$X/policies4.sh samples/eval/\$n-val.pkl $GT \$t)
            m2=\$($SB --parsable $SB_CPU_ARGS --dependency=afterok:\$b --job-name=0011-mergemean-\$k slurm/merge_eval.sh \$t)
            echo eval_pol_\$k=\$a; echo eval_merge_\$k=\$m; echo eval_polmean_\$k=\$b; echo eval_mergemean_\$k=\$m2
        done")
    while IFS='=' read -r key val; do if [[ "$key" == eval_* ]]; then record "$key" "$val"; fi; done <<< "$ids"
    echo "Evaluation submitted (~4-5 h if nodes are free). Then run: bash $0 eval-status"
    ;;
eval-status)
    need_conn
    ids=$(grep '^eval_' "$JOBS" | cut -d= -f2 | paste -sd, -)
    remote "cd $E
        sacct -j $ids -X -o JobID%16,JobName%26,State%14,Elapsed
        echo; echo '== sampling (expect Saved 44097 scenes per model)'
        grep -h -E 'Saved|FAILED' slurm_logs/0011-eval-sample-$(job eval_sample).out 2>/dev/null
        echo; diskusage_report 2>/dev/null | grep scratch
        for f in \$(ls slurm_logs/0011-merge*-*.out 2>/dev/null); do
            echo; echo \"== \$f\"; grep -E 'chunks|^===|^(soft_map|map|min_fde|miss_rate) |rror' \$f
        done"
    ;;
status)
    need_conn
    remote "cd $E; squeue -u \$USER
        for f in \$(ls -t slurm_logs/0011-*.out 2>/dev/null | head -4); do echo; echo \"== \$f\"; tail -c 600 \$f; echo; done"
    ;;
*)
    sed -n 2,11p "$0"; exit 1 ;;
esac
