#!/bin/bash
# Compare model upgrades on validation accuracy only. The test set is not loaded.
#   Submit from repo root: sbatch src/step1_experiments.sbatch
#SBATCH --job-name=asl-step1
#SBATCH --partition=students
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/step1_%j.out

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

run() {
    local name=$1; shift
    for seed in 42 43 44; do
        echo "=== $name seed $seed"
        python src/train_signs.py --data-root "$DATA_ROOT" --no-test \
            --run-name "step1_${name}_s${seed}" --seed "$seed" "$@"
    done
}

run base
run hand        --features hand
run hand_aug    --features hand --strong-augment
run hand_aug_attn --features hand --strong-augment --pooling attention
run hand_aug_attn_drop --features hand --strong-augment --pooling attention --dropout 0.5