#!/bin/bash
#SBATCH --job-name=shop32
#SBATCH --array=0-8
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:45:00
#SBATCH -o logs/shop32_%A_%a.out
#SBATCH -e logs/shop32_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(2 2 2 4 4 4 32 32 32)
MS=(32 32 32 32 32 32 64 64 64)
SEEDS=(1 2 3 1 2 3 1 2 3)
i=$SLURM_ARRAY_TASK_ID
cd "$SLURM_SUBMIT_DIR"
echo "CERT p=${PS[$i]} m=${MS[$i]} pseed=${SEEDS[$i]}"
python toy.py --certify --m "${MS[$i]}" --p "${PS[$i]}" --amp 0.03 --phi-gain 2 \
  --y-dim 64 --s-hidden 128 --problem-seed "${SEEDS[$i]}"
