#!/bin/bash
#SBATCH --job-name=asl-train
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --output=/hpc/rregistr/366_final_project/logs/train_%j.out
#SBATCH --error=/hpc/rregistr/366_final_project/logs/train_%j.err

set -euo pipefail
source /hpc/rregistr/366_final_project/asl_env/bin/activate

cd /hpc/rregistr/366_final_project
python src/train_signs.py --data-root /hpc/rregistr/366_final_project/data --run-name "${RUN_NAME:-baseline}"