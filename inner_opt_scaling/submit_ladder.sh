#!/bin/bash
# many-to-many ladder from frozen origin cell: p=2, m in {2,3,4,5,6},
# shared A for m>2 (identity at m=2), 5 seeds, 2 methods = 50 tasks.
# frozen: gain-2 base, kink amp 0.03, ldpp 0.005, w512, slack-lr 3e-3, 60k.
# m=8/p=2 certified INFEASIBLE -> excluded.
#SBATCH --job-name=ladder
#SBATCH --array=0-49
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/ladder_%A_%a.out
#SBATCH -e logs/ladder_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
MS=(2 3 4 5 6)
method=${METHODS[$((i % 2))]}
m=${MS[$(((i / 2) % 5))]}
seed=$((i / 10))
extra=""
if [ "$m" -eq 2 ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m "$m" --p 2 $extra --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --seed "$seed" --steps 60000 --out-dir results_ladder --tag "ladder"
