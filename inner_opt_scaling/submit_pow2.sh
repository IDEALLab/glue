#!/bin/bash
# 9x9 grid extension runs at y64/sh128: new rows p in {64,128,256},
# all certified-feasible m rungs (m<=p): 7+8+9 = 24 cells x 2 methods
# x 10 seeds = 480 tasks. All m>p cells certified infeasible (frac 0.0).
#SBATCH --job-name=powgrid2
#SBATCH --array=0-479
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH -o logs/pow2_%A_%a.out
#SBATCH -e logs/pow2_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(64 64 64 64 64 64 64 \
    128 128 128 128 128 128 128 128 \
    256 256 256 256 256 256 256 256 256)
MS=(1 2 4 8 16 32 64 \
    1 2 4 8 16 32 64 128 \
    1 2 4 8 16 32 64 128 256)
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
method=${METHODS[$((i % 2))]}
c=$(((i / 2) % 24))
seed=$((i / 48))
p=${PS[$c]}
m=${MS[$c]}
extra=""
if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p "$p" $extra --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --y-dim 64 --s-hidden 128 --seed "$seed" --steps 60000 \
  --out-dir results_pow2 --tag "pow2"
