#!/usr/bin/env bash
# Run the FLUX editing evaluation (edit_eval.py), one background process per GPU.
# Keeps running after the terminal closes. Run it again to continue an interrupted run.
#
# Usage (from project root):
#   bash src/analysis/steering_direction/run_edit_eval.sh "0 3 6 7"
#   bash src/analysis/steering_direction/run_edit_eval.sh "0 3 6 7" --dry-run
#
# Logs: experiments/steering_eval/logs/shard_<i>.log
# Extra arguments for edit_eval.py and another log folder, e.g. the aspect-ratio check:
#   LOG_DIR=experiments/steering_eval/logs_aspect \
#   EXTRA_ARGS="--aspect --out_name=edits_aspect --n_photos=100 --groups=paper_beta0,orig_per_image,flux_empty" \
#   bash src/analysis/steering_direction/run_edit_eval.sh "2 3"
set -o errexit -o nounset -o pipefail

GPUS=(${1:?"pass GPU ids, e.g. \"0 3 6 7\""})
DRY_RUN=${2:-}

cd "$(dirname "$0")"
while [ ! -f pyproject.toml ]; do cd ..; done
# shared Hugging Face cache next to the project folder, if there is one
if [ -z "${HF_HUB_CACHE:-}" ] && [ -d ../hf-cache/hub ]; then export HF_HUB_CACHE="$(cd ../hf-cache/hub && pwd)"; fi
LOG_DIR=${LOG_DIR:-experiments/steering_eval/logs}
EXTRA_ARGS=${EXTRA_ARGS:-}
mkdir -p "$LOG_DIR"

if pgrep -u "$USER" -f "^python src/analysis/steering_direction/edit_eval.py" >/dev/null; then
    echo "edit_eval.py is already running; stop it first" >&2
    exit 1
fi
for g in "${GPUS[@]}"; do
    used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -gt 1024 ]; then
        echo "GPU $g already uses ${used} MiB; pick free GPUs (nvidia-smi)" >&2
        exit 1
    fi
done

n=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
    echo "GPU ${GPUS[$i]}: shard $i/$n -> $LOG_DIR/shard_$i.log"
    [ "$DRY_RUN" = "--dry-run" ] && continue
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUS[$i]} PYTHONUNBUFFERED=1 \
        nohup setsid bash scripts/schedule_python.sh src/analysis/steering_direction/edit_eval.py \
        --shard="$i" --n_shards="$n" $EXTRA_ARGS >"$LOG_DIR/shard_$i.log" 2>&1 </dev/null &
done
