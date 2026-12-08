#!/bin/bash
# Extract keypoints for every clip in manifest.csv, split across 5 CPU nodes.
#   Submit from repo root: sbatch data/feature_extraction/extract.sbatch
#   Watch:                 squeue -u $USER ; tail -f logs/extract_*.out
# Safe to resubmit: finished clips are skipped.
#SBATCH --job-name=asl-extract
#SBATCH --partition=students
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=03:30:00
#SBATCH --output=logs/extract_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

if [[ "$USER" == rregistr* ]]; then
    source /home/rregistr/miniconda3/etc/profile.d/conda.sh
    conda activate asl_mp
    DATA_ROOT="$SLURM_SUBMIT_DIR/data"
else
    source /hpc/gkobea/miniconda3/etc/profile.d/conda.sh
    conda activate asl
    DATA_ROOT="${ASL_DATA_ROOT:-/hpc/gkobea/asl-data}"
fi

NUM_SHARDS=${NUM_SHARDS:-5}
LIMIT=${LIMIT:-0}
echo "Node $(hostname), shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS}, $(nproc) CPUs"

python data/feature_extraction/extract_keypoints.py \
    --data-root "$DATA_ROOT" \
    --shard "${SLURM_ARRAY_TASK_ID}" --num-shards "${NUM_SHARDS}" \
    --workers "${SLURM_CPUS_PER_TASK}" --limit "${LIMIT}"