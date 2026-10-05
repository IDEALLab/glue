#!/bin/bash
#SBATCH --job-name=tail2
#SBATCH --array=0-5
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH -o logs/tail2_%A_%a.out
#SBATCH -e logs/tail2_%A_%a.err
export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment
i=$SLURM_ARRAY_TASK_ID
ldpp_list=(0.005 0.01)
ldpp=${ldpp_list[$((i / 3))]}
j=$((i % 3))
cd "$SLURM_SUBMIT_DIR"
common="--m 4 --p 4 --identity-a --phi-gain 2 --amp 0.05 --seed 0 --steps 40000 --out-dir results_tail2"
if [ "$j" -eq 2 ]; then
  python toy.py --method baseline $common --lambda-dpp "$ldpp" --tag "ref40k_ldpp${ldpp}"
else
  widths=(256 512); w=${widths[$j]}
  python toy.py --method inner $common --lambda-dpp "$ldpp" \
    --slack-hidden "$w" --slack-lr 0.003 --tag "w${w}_lr0.003_40k_ldpp${ldpp}"
fi
