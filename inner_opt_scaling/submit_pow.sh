#!/bin/bash
# power-grid runs at y64/sh128: p in {2,4,8,16,32} x m in {1,2,4,8,16}
# (25 cells) + m=32 for p in {8,16,32} (3 cells) = 28 cells x 2 methods
# x 10 seeds = 560 tasks. p=1 row reused from results_hr.
#SBATCH --job-name=powgrid
#SBATCH --array=0-559
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH -o logs/pow_%A_%a.out
#SBATCH -e logs/pow_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(2 2 2 2 2 4 4 4 4 4 8 8 8 8 8 16 16 16 16 16 32 32 32 32 32 8 16 32)
MS=(1 2 4 8 16 1 2 4 8 16 1 2 4 8 16 1 2 4 8 16 1 2 4 8 16 32 32 32)
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
method=${METHODS[$((i % 2))]}
c=$(((i / 2) % 28))
seed=$((i / 56))
p=${PS[$c]}
m=${MS[$c]}
extra=""
if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p "$p" $extra --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --y-dim 64 --s-hidden 128 --seed "$seed" --steps 60000 \
  --out-dir results_pow --tag "pow"
