#!/bin/bash
# certify frontier for high-ratio ladder: (y_dim, m) grid at p=1
#SBATCH --job-name=cert32b
#SBATCH --array=0-9
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/cert32b_%A_%a.out
#SBATCH -e logs/cert32b_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
YD=(32 32 64 64 64 96 96 128 128 128)
MM=(24 32 32 48 64 48 64 64 96 128)
cd "$SLURM_SUBMIT_DIR"
echo "CERT ydim=${YD[$i]} sh=$((2 * YD[i])) m=${MM[$i]}"
python toy.py --certify --m "${MM[$i]}" --p 1 --amp 0.03 --phi-gain 2 --y-dim "${YD[$i]}" --s-hidden $((2 * YD[i]))
