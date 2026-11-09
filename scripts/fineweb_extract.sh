#!/usr/bin/env bash
# Extract the FineWeb .bin files that fineweb_prepare.sh starts from: FineWeb-Edu
# documents embedded with EmbeddingGemma (details in fineweb_extract.py).
# Writes $DATA (80M_float.bin) and $QUERY (80M_query.bin); intermediate files go
# to $WORK_DIR (parquet files ~290 GB, chunk embeddings ~250 GB; delete it after).
#
#   PYTHON=/path/to/env/bin/python DATA_DIR=/data/fineweb bash scripts/fineweb_extract.sh
#
# With Slurm (default when sbatch exists), the script submits MAX_GPUS /
# GPUS_PER_JOB embedding jobs, a parquet prefetch job, and a merge job that runs
# after them, and returns. With LAUNCHER=local, every GPU of this machine embeds
# and the script waits. Each GPU runs a worker that claims chunks not done yet,
# so re-running after an interruption continues where it stopped.
set -euo pipefail
source "$(dirname "$0")/fineweb_env.sh"

PYTHON=${PYTHON:-python3}
WORK_DIR=${WORK_DIR:-$DATA_DIR/fineweb_extract}
NUM_DATA=${NUM_DATA:-80000000}
NUM_QUERIES=${NUM_QUERIES:-10000}
read -r -a PLAN_ARGS <<< "${PLAN_ARGS:-}"    # extra plan options, e.g. "--chunk-rows 250000"
read -r -a EMBED_ARGS <<< "${EMBED_ARGS:-}"  # extra embed options, e.g. "--batch-tokens 65536"
LAUNCHER=${LAUNCHER:-$(command -v sbatch >/dev/null && echo slurm || echo local)}

# Slurm settings (LAUNCHER=slurm). sbatch's own SBATCH_* variables also apply.
MAX_GPUS=${MAX_GPUS:-4}             # GPUs in total
GPUS_PER_JOB=${GPUS_PER_JOB:-1}     # GPUs per job (one node); MAX_GPUS / GPUS_PER_JOB jobs
CPUS_PER_GPU=${CPUS_PER_GPU:-8}
MEM_PER_GPU=${MEM_PER_GPU:-32}      # GB
PARTITION=${PARTITION:-}            # empty = the cluster default
TIME_LIMIT=${TIME_LIMIT:-}          # per job; empty = the partition default

EXTRACT=("$PYTHON" "$REPO/scripts/fineweb_extract.py" --work-dir "$WORK_DIR")
EMBED=("${EXTRACT[@]}" embed --parallel "${EMBED_ARGS[@]}")
MERGE=("${EXTRACT[@]}" merge --data-out "$DATA" --query-out "$QUERY")
XLOG="$LOG_DIR/fineweb_extract"
mkdir -p "$WORK_DIR" "$XLOG"

if [[ -f "$DATA" && -f "$QUERY" ]]; then
    echo "exists: $DATA, $QUERY"
    exit 0
fi
echo "FineWeb extract: $NUM_DATA data + $NUM_QUERIES query vectors -> $DATA, $QUERY"

# 1. Plan: parquet files, data/query rows, chunks; download the model.
run_logged fineweb_extract_plan "${EXTRACT[@]}" plan \
    --num-data "$NUM_DATA" --num-queries "$NUM_QUERIES" "${PLAN_ARGS[@]}"
MISSING=$("${EXTRACT[@]}" status --missing)

# 2. Embed the missing chunks, then 3. merge them into $DATA and $QUERY.
if [[ $LAUNCHER == slurm ]]; then
    ACTIVE=$(squeue -h -u "$USER" -n fineweb_embed,fineweb_merge -o '%i %j %T' || true)
    if [[ -n $ACTIVE ]]; then
        echo "FineWeb extraction jobs are already queued or running; not submitting:" >&2
        echo "$ACTIVE" >&2
        exit 1
    fi
    SBATCH=(sbatch --parsable ${PARTITION:+-p "$PARTITION"} ${TIME_LIMIT:+-t "$TIME_LIMIT"})
    DEP=()
    if [[ -n $MISSING ]]; then
        # Prefetch the parquet files in chunk order while the GPUs run (workers
        # also fetch what they read; a file lock prevents double downloads).
        if [[ -z $(squeue -h -u "$USER" -n fineweb_download -o %i || true) ]]; then
            DOWNLOAD_JOB=$("${SBATCH[@]}" -J fineweb_download -c 4 --mem=8G \
                -o "$XLOG/download_%j.log" --wrap "$(printf '%q ' "${EXTRACT[@]}" download \
                --chunk "$MISSING" --workers "${DOWNLOAD_WORKERS:-8}")")
            echo "submitted parquet prefetch $DOWNLOAD_JOB"
        fi
        JOBS=()
        for ((j = 0; j < (MAX_GPUS + GPUS_PER_JOB - 1) / GPUS_PER_JOB; j++)); do
            JOBS+=("$("${SBATCH[@]}" -J fineweb_embed --gres="gpu:$GPUS_PER_JOB" \
                -c $((CPUS_PER_GPU * GPUS_PER_JOB)) --mem=$((MEM_PER_GPU * GPUS_PER_JOB))G \
                -o "$XLOG/embed_%j.log" --wrap "$(printf '%q ' "${EMBED[@]}")")")
        done
        echo "submitted ${#JOBS[@]} embed jobs x $GPUS_PER_JOB GPUs: ${JOBS[*]} (chunks $MISSING)"
        DEP=(--dependency="afterok:$(IFS=:; echo "${JOBS[*]}")" --kill-on-invalid-dep=yes)
    fi
    MERGE_JOB=$("${SBATCH[@]}" -J fineweb_merge "${DEP[@]}" -c 4 --mem=16G \
        -o "$XLOG/merge_%j.log" --wrap "$(printf '%q ' "${MERGE[@]}")")
    echo "submitted merge $MERGE_JOB"
    echo "logs: $XLOG; progress: $(printf '%q ' "${EXTRACT[@]}") status"
    echo "If an embed job fails, the merge is cancelled; re-run this script to continue."
else
    if [[ -n $MISSING ]]; then
        run_logged fineweb_extract_embed "${EMBED[@]}"
    fi
    run_logged fineweb_extract_merge "${MERGE[@]}"
fi
