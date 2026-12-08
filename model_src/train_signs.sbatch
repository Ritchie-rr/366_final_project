#!/bin/bash
# Train the 240-word ASL model on a GPU node.
#   Submit from repo root:
#     sbatch scripts/slurm/train_signs.sbatch --run-name step1_hand_aug_attn_s44 --features hand --strong-augment --pooling attention --wandb
#   Watch:
#     squeue -u $USER ; tail -f logs/train_*.out
#SBATCH --job-name=asl-train
#SBATCH --partition=students
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --output=logs/train_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

if [[ "$USER" == rregistr* ]] || [ -d "/home/rregistr/miniconda3" ]; then
    source /home/rregistr/miniconda3/etc/profile.d/conda.sh
    conda activate asl_mp
    DATA_ROOT="$SLURM_SUBMIT_DIR/data"
else
    source /hpc/gkobea/miniconda3/etc/profile.d/conda.sh
    conda activate asl
    DATA_ROOT="${ASL_DATA_ROOT:-/hpc/gkobea/asl-data}"
fi

python train.py --data-root "$DATA_ROOT" "$@"