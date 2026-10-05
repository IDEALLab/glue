#!/bin/bash
# high-ratio ladder at y_dim=64/s_hidden=128, p=1: m in {1,2,4,8,16,32}
# (m=32 uses problem-seed 1; m=24 uncertified, skipped). 10 seeds x 2 = 120.
#SBATCH --job-name=hr_ladder
#SBATCH --array=0-119
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH -o logs/hr_%A_%a.out
#SBATCH -e logs/hr_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
MS=(1 2 4 8 16 32)
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
method=${METHODS[$((i % 2))]}
r=$(((i / 2) % 6))
m=${MS[$r]}
seed=$((i / 12))
extra=""
if [ "$m" -eq 1 ]; then extra="--identity-a"; fi
pseed=0
if [ "$m" -eq 32 ]; then pseed=1; fi
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p 1 $extra --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --y-dim 64 --s-hidden 128 --problem-seed "$pseed" \
  --seed "$seed" --steps 60000 --out-dir results_hr --tag "hr"
