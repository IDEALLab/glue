#!/bin/bash
# 10-seed top-up: seeds 5-9 for all 23 existing rungs (230) + new m=8,p=6
# rung with problem-seed 1, seeds 0-9 (20) = 250 tasks.
#SBATCH --job-name=s10
#SBATCH --array=0-249
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/s10_%A_%a.out
#SBATCH -e logs/s10_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
PS=(1 1 1 1 1 1 2 2 2 2 2 4 4 4 4 6 6 6 6 8 8 8 8)
MS=(1 2 3 4 5 6 2 3 4 5 6 4 5 6 7 6 7 9 10 8 9 10 11)
cd "$SLURM_SUBMIT_DIR"
common="--phi-gain 2 --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 --steps 60000"
if [ "$i" -lt 230 ]; then
  method=${METHODS[$((i % 2))]}
  rung=$(((i / 2) % 23))
  p=${PS[$rung]}
  m=${MS[$rung]}
  seed=$((5 + i / 46))
  extra=""
  if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
  python toy.py --method "$method" --m "$m" --p "$p" $extra $common \
    --seed "$seed" --out-dir results_seeds59 --tag "s59"
else
  j=$((i - 230))
  method=${METHODS[$((j % 2))]}
  seed=$((j / 2))
  python toy.py --method "$method" --m 8 --p 6 --problem-seed 1 $common \
    --seed "$seed" --out-dir results_m8p6 --tag "pseed1"
fi
