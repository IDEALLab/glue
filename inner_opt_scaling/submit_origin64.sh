#!/bin/bash
# origin re-validation at y_dim=64/s_hidden=128: m=p=1, 2 methods x 5 seeds
#SBATCH --job-name=origin64
#SBATCH --array=0-9
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/origin64_%A_%a.out
#SBATCH -e logs/origin64_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
method=${METHODS[$((i % 2))]}
seed=$((i / 2))
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m 1 --p 1 --identity-a --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --y-dim 64 --s-hidden 128 --seed "$seed" --steps 60000 \
  --out-dir results_origin64 --tag "y64"
