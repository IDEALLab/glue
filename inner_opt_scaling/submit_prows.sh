#!/bin/bash
# p-grid rows under frozen-cell settings: (p=4, m in 4,5,6,7) + (p=6, m in
# 6,7,9,10; m=8 skipped: pathological A-draw, certify q50=0.015), 5 seeds,
# 2 methods = 80 tasks.
#SBATCH --job-name=prows
#SBATCH --array=0-79
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/prows_%A_%a.out
#SBATCH -e logs/prows_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
PS=(4 4 4 4 6 6 6 6)
MS=(4 5 6 7 6 7 9 10)
method=${METHODS[$((i % 2))]}
rung=$(((i / 2) % 8))
p=${PS[$rung]}
m=${MS[$rung]}
seed=$((i / 16))
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p "$p" --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --seed "$seed" --steps 60000 --out-dir results_prows --tag "prow"
