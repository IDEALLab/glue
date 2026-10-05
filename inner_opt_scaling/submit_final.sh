#!/bin/bash
# reconstruction cell, final: amp 0.03, ldpp 0.005, w512 lr3e-3, 60k steps,
# seeds 0-4, both methods = 10 tasks
#SBATCH --job-name=recon_final
#SBATCH --array=0-9
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/recon_final_%A_%a.out
#SBATCH -e logs/recon_final_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
METHODS=(baseline inner)
method=${METHODS[$((i % 2))]}
seed=$((i / 2))
cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m 4 --p 4 --identity-a --phi-gain 2 \
  --amp 0.03 --lambda-dpp 0.005 --slack-hidden 512 --slack-lr 0.003 \
  --seed "$seed" --steps 60000 --out-dir results_final --tag "cell60k"
