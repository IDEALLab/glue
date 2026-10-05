#!/bin/bash
#SBATCH --job-name=cert64
#SBATCH --array=0-5
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/cert64_%A_%a.out
#SBATCH -e logs/cert64_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
MM=(1 2 4 8 16 24)
i=$SLURM_ARRAY_TASK_ID
cd "$SLURM_SUBMIT_DIR"
echo "CERT ydim=64 sh=128 m=${MM[$i]} pseed=0"
python toy.py --certify --m "${MM[$i]}" --p 1 --amp 0.03 --phi-gain 2 \
  --y-dim 64 --s-hidden 128
