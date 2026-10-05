#!/bin/bash
#SBATCH --job-name=cert32c
#SBATCH --array=0-7
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/cert32c_%A_%a.out
#SBATCH -e logs/cert32c_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
PSEED=$((1 + i % 4))
if [ "$i" -lt 4 ]; then YD=64; SH=128; M=32; else YD=32; SH=64; M=24; fi
cd "$SLURM_SUBMIT_DIR"
echo "CERT ydim=$YD sh=$SH m=$M pseed=$PSEED"
python toy.py --certify --m "$M" --p 1 --amp 0.03 --phi-gain 2 \
  --y-dim "$YD" --s-hidden "$SH" --problem-seed "$PSEED"
