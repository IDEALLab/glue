#!/bin/bash
# certify frontier for high-ratio ladder: (y_dim, m) grid at p=1
#SBATCH --job-name=cert32
#SBATCH --array=0-11
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/cert32_%A_%a.out
#SBATCH -e logs/cert32_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
YD=(32 32 32 32 32 32 32 64 64 64 64 96)
MM=(1  2  4  8  16 24 32 16 32 48 64 64)
cd "$SLURM_SUBMIT_DIR"
echo "CERT ydim=${YD[$i]} m=${MM[$i]}"
python toy.py --certify --m "${MM[$i]}" --p 1 --amp 0.03 --phi-gain 2 --y-dim "${YD[$i]}"
