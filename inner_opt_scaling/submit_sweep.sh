#!/bin/bash
# sbatch array: 2 methods x 5 m values x 3 seeds = 30 tasks.
# m=8/p=4 certified INFEASIBLE (direct-opt resid ~0.29) -> excluded.
# usage: sbatch submit_sweep.sh   (from this directory)
#SBATCH --job-name=ss_sweep
#SBATCH --array=0-29
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/ss_sweep_%A_%a.out
#SBATCH -e logs/ss_sweep_%A_%a.err

export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment

METHODS=(baseline inner)
MS=(2 4 5 6 7)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
method=${METHODS[$((i % 2))]}
m=${MS[$(((i / 2) % 5))]}
seed=${SEEDS[$((i / 10))]}

cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p 4 --seed "$seed" \
  --steps 20000 --out-dir results_g6
