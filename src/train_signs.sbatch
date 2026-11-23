#!/bin/bash
# Train the 240-word model after extraction has finished.
#   Submit:  sbatch src/train_signs.sbatch
#   Watch:   squeue -u $USER ; tail -f /hpc/gkobea/asl-data/logs/train_*.out
#   Results: /hpc/gkobea/asl-data/runs/baseline/results.json
#SBATCH --job-name=asl-train
#SBATCH --partition=students
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --output=/hpc/gkobea/asl-data/logs/train_%j.out

set -euo pipefail
source /hpc/gkobea/miniconda3/etc/profile.d/conda.sh
conda activate asl

cd /hpc/gkobea/asl_project
python src/train_signs.py --data-root /hpc/gkobea/asl-data --run-name "${RUN_NAME:-baseline}"
