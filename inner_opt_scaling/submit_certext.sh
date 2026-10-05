#!/bin/bash
# certify the 9x9 grid extension at y64/sh128:
#  - new rows p in {64,128,256} x m in {1,2,4,8,16,32,64,128,256} = 27 cells
#  - existing rows p in {1,2,4,8,16,32} x new cols m in {128,256} = 12 cells
# total 39 cells
#SBATCH --job-name=certext
#SBATCH --array=0-38
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:30:00
#SBATCH -o logs/certext_%A_%a.out
#SBATCH -e logs/certext_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
PS=(64 64 64 64 64 64 64 64 64 \
    128 128 128 128 128 128 128 128 128 \
    256 256 256 256 256 256 256 256 256 \
    1 1 2 2 4 4 8 8 16 16 32 32)
MS=(1 2 4 8 16 32 64 128 256 \
    1 2 4 8 16 32 64 128 256 \
    1 2 4 8 16 32 64 128 256 \
    128 256 128 256 128 256 128 256 128 256 128 256)
i=$SLURM_ARRAY_TASK_ID
p=${PS[$i]}
m=${MS[$i]}
extra=""
if [ "$m" -eq "$p" ]; then extra="--identity-a"; fi
cd "$SLURM_SUBMIT_DIR"
echo "CERT p=$p m=$m"
python toy.py --certify --m "$m" --p "$p" $extra --amp 0.03 --phi-gain 2 \
  --y-dim 64 --s-hidden 128
