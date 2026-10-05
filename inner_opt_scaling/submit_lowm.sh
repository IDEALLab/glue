#!/bin/bash
# lower-triangle fill (m < p, redundant slacks): proves the boundary is
# exactly m<=p. 11 rungs x 2 methods x 10 seeds = 220 tasks + 11 certs.
#SBATCH --job-name=lowm
#SBATCH --array=0-230
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/lowm_%A_%a.out
#SBATCH -e logs/lowm_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(2 4 4 4 6 6 6 8 8 8 8)
MS=(1 1 2 3 2 4 5 2 4 6 7)
i=$SLURM_ARRAY_TASK_ID
cd "$SLURM_SUBMIT_DIR"
common="--phi-gain 2 --amp 0.03"
if [ "$i" -ge 220 ]; then
  r=$((i - 220))
  echo "CERT p=${PS[$r]} m=${MS[$r]}"
  python toy.py --certify --m "${MS[$r]}" --p "${PS[$r]}" $common
else
  METHODS=(baseline inner)
  method=${METHODS[$((i % 2))]}
  r=$(((i / 2) % 11))
  seed=$((i / 22))
  python toy.py --method "$method" --m "${MS[$r]}" --p "${PS[$r]}" $common \
    --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
    --seed "$seed" --steps 60000 --out-dir results_lowm --tag "lowm"
fi
