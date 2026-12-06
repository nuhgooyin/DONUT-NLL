#!/bin/bash -l
# Login-node driver for clusters without room for raw + processed training data: for each batch of
# training shards, download -> size check vs bucket -> count scenarios -> preprocess_train.sh with
# DELETE_RAW=1 -> verify the processed count grew by exactly the scenario count. Stops at the first
# problem, so it is safe to rerun (downloads use --no-clobber).
#
# Run from the repo root, fully detached so a dropped SSH connection can't kill it:
#   SB_CPU="sbatch --account=... ..." FIRST=0 LAST=999 BATCH=100 SKIP="0 1" \
#     setsid nohup slurm/stream_train.sh > stream_train.log 2>&1 < /dev/null & disown
# Env: SB_CPU (required; this cluster's CPU-job prefix, CLUSTER_RUNBOOK.md section 2),
#      FIRST/LAST (shard range, default 0-999), BATCH (files per batch, default 100),
#      SKIP (space-separated shard numbers already processed), LIMIT_GIB (stop if scratch use is
#      projected above this, default: no limit).
set -uo pipefail

: "${SB_CPU:?set SB_CPU to the CPU-job sbatch prefix of this cluster}"
FIRST=${FIRST:-0}; LAST=${LAST:-999}; BATCH=${BATCH:-100}; SKIP=" ${SKIP:-} "; LIMIT_GIB=${LIMIT_GIB:-0}
REPO=$PWD
RAW=$REPO/data/waymo/raw/training
PROC=$REPO/data/waymo/processed/train
WORK=$REPO/stream_train
BUCKET=gs://waymo_open_dataset_motion_v_1_3_0/uncompressed/scenario/training
G=~/google-cloud-sdk/bin/gcloud
module load StdEnv/2023 python/3.11 >/dev/null 2>&1

log() { echo "[$(date '+%F %T')] $*"; }
die() { log "STOP: $*"; exit 1; }
scratch_gib() {
    diskusage_report 2>/dev/null | awk '/\/scratch/ {u=$4; sub("/","",u); v=u+0;
        if (u ~ /KiB/) v/=1048576; else if (u ~ /MiB/) v/=1024; else if (u ~ /TiB/) v*=1024;
        printf "%.1f", v; exit}'
}
mkdir -p "$RAW" "$PROC" "$WORK" "$REPO/slurm_logs"

# Bucket sizes once; batch lists over the requested shards minus SKIP.
[ -s "$WORK/bucket_sizes.txt" ] || $G storage ls -l "$BUCKET/*" \
    | awk '$3 ~ /^gs/ {n=$3; sub(".*/","",n); print n, $1}' | sort > "$WORK/bucket_sizes.txt" \
    || die "bucket listing failed"
shards=()
for ((s = FIRST; s <= LAST; s++)); do [[ "$SKIP" == *" $s "* ]] || shards+=("$s"); done
nbatches=$(( (${#shards[@]} + BATCH - 1) / BATCH ))
log "shards $FIRST-$LAST minus [${SKIP# }]: ${#shards[@]} files in $nbatches batches of $BATCH"

for ((b = 0; b < nbatches; b++)); do
    list=$WORK/batch_$b.txt
    printf "$BUCKET/training.tfrecord-%05d-of-01000\n" "${shards[@]:b*BATCH:BATCH}" > "$list"
    [ -f "$WORK/batch_$b.done" ] && { log "batch $b already done, skipping"; continue; }
    log "=== batch $((b + 1))/$nbatches: $(head -1 "$list" | sed 's#.*/##') .. $(tail -1 "$list" | sed 's#.*/##') ==="
    left=$(ls "$RAW" | grep -c tfrecord || true)
    [ "$left" = 0 ] || die "raw dir already has $left tfrecord files before batch $b"
    used0=$(scratch_gib); log "scratch before batch: ${used0} GiB"

    t0=$(date +%s)
    $G storage cp --no-clobber -I "$RAW/" < "$list" > "$WORK/download_$b.log" 2>&1 \
        || die "gcloud cp failed for batch $b (see $WORK/download_$b.log)"
    t1=$(date +%s)
    bad=0; bytes=0
    while read -r url; do
        f=${url##*/}
        exp=$(awk -v f="$f" '$1==f {print $2}' "$WORK/bucket_sizes.txt")
        got=$(stat -c %s "$RAW/$f" 2>/dev/null || echo missing)
        [ "$exp" = "$got" ] || { log "SIZE MISMATCH $f expected $exp got $got"; bad=1; }
        bytes=$((bytes + ${got/missing/0}))
    done < "$list"
    [ "$bad" = 0 ] || die "size check failed for batch $b"
    log "download ok: $(wc -l < "$list") files, $bytes bytes, $((t1 - t0)) s"

    python "$REPO/slurm/count_tfrecords.py" "$RAW"/*tfrecord* > "$WORK/count_$b.txt" || die "count failed"
    scen=$(awk '$1=="TOTAL" {print $2}' "$WORK/count_$b.txt")
    before=$(ls "$PROC" | wc -l)
    jid=$($SB_CPU --parsable --export=ALL,DELETE_RAW=1 slurm/preprocess_train.sh) || die "sbatch failed"
    log "batch scenarios $scen; processed before $before; submitted preprocess array $jid"
    while squeue -h -j "$jid" 2>/dev/null | grep -q .; do sleep 60; done
    # Accounting can lag the queue: wait until every task has a final state before judging them.
    for _ in $(seq 20); do
        sacct -j "$jid" -X -n --format=State | grep -qvE 'COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL' || break
        sleep 30
    done
    notok=$(sacct -j "$jid" -X -n --format=State | grep -vc COMPLETED || true)
    after=$(ls "$PROC" | wc -l); left=$(ls "$RAW" | grep -c tfrecord || true)
    log "processed after $after (grew $((after - before)), expected $scen); raw left $left"
    [ "$notok" = 0 ] || die "array $jid had $notok non-COMPLETED tasks (rerun: --array=<ids> --export=ALL,CHUNKS=10,DELETE_RAW=1)"
    [ $((after - before)) = "$scen" ] || die "processed count mismatch for batch $b"
    [ "$left" = 0 ] || die "raw files left after batch $b"
    touch "$WORK/batch_$b.done"

    used=$(scratch_gib); remaining=$((nbatches - b - 1))
    proj=$(awk -v u="$used" -v p="$used0" -v r="$remaining" 'BEGIN{printf "%.1f", u + (u-p)*r}')
    log "BATCH $((b + 1)) DONE. scratch ${used} GiB; projected at end ${proj} GiB"
    if [ "$LIMIT_GIB" != 0 ] && [ "$remaining" -gt 0 ] && awk -v p="$proj" -v l="$LIMIT_GIB" 'BEGIN{exit !(p > l)}'; then
        die "projected ${proj} GiB exceeds LIMIT_GIB=${LIMIT_GIB}"
    fi
done
log "ALL BATCHES DONE: processed train scenes $(ls "$PROC" | wc -l)"
