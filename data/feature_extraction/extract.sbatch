#!/bin/bash
#SBATCH --job-name=asl_extract
#SBATCH --output=/hpc/rregistr/366_final_project/logs/extract_%j.out
#SBATCH --error=/hpc/rregistr/366_final_project/logs/extract_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G

set -euo pipefail

cd /hpc/rregistr/366_final_project/data

source ~/miniconda3/etc/profile.d/conda.sh
conda activate asl_mp

python feature_extraction/extract_keypoints.py \
  --manifest manifest.csv \
  --data-root /hpc/rregistr/366_final_project/data \
  --out-dir keypoints \
  --workers 8