#!/bin/bash
# extension rows: p=1 (m 1,2,3,4,5,6; m=4 hard-basin flagged) + p=8
# (m 8,9,10,11; all certified), 5 seeds, 2 methods = 100 tasks.
#SBATCH --job-name=ext
#SBATCH --array=0-99
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/ext_%A_%a.out
#SBATCH -e logs/ext_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
PS=(1 1 1 1 1 1 8 8 8 8)
MS=(1 2 3 4 5 6 8 9 10 11)
method=${METHODS[$((i % 2))]}
rung=$(((i / 2) % 10))
p=${PS[$rung]}
m=${MS[$rung]}
seed=$((i / 20))
extra=""
if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p "$p" $extra --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --seed "$seed" --steps 60000 --out-dir results_ext --tag "ext"
