#!/bin/bash
# certify the full power-of-2 grid at y64/sh128: p in {1,2,4,8,16,32} x
# m in {1,2,4,8,16,32,64} = 42 cells
#SBATCH --job-name=certpow
#SBATCH --array=0-41
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:45:00
#SBATCH -o logs/certpow_%A_%a.out
#SBATCH -e logs/certpow_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(1 2 4 8 16 32)
MS=(1 2 4 8 16 32 64)
i=$SLURM_ARRAY_TASK_ID
p=${PS[$((i / 7))]}
m=${MS[$((i % 7))]}
extra=""
if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
echo "CERT p=$p m=$m"
python toy.py --certify --m "$m" --p "$p" $extra --amp 0.03 --phi-gain 2 \
  --y-dim 64 --s-hidden 128
