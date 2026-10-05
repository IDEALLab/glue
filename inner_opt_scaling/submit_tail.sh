#!/bin/bash
# tail-killer: inner slack-head width {128,256} x slack lr {1e-3,3e-3}
# (4 inner) + 1 baseline ref, at amp 0.05 ldpp 0.005, plus same at ldpp 0.01
# = 10 tasks.
#SBATCH --job-name=tail
#SBATCH --array=0-9
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/tail_%A_%a.out
#SBATCH -e logs/tail_%A_%a.err

export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment

i=$SLURM_ARRAY_TASK_ID
ldpp_list=(0.005 0.01)
ldpp=${ldpp_list[$((i / 5))]}
j=$((i % 5))

cd "$SLURM_SUBMIT_DIR"
common="--m 4 --p 4 --identity-a --phi-gain 2 --amp 0.05 --seed 0 --steps 20000 --out-dir results_tail"
if [ "$j" -eq 4 ]; then
  python toy.py --method baseline $common --lambda-dpp "$ldpp" --tag "ref_ldpp${ldpp}"
else
  widths=(128 128 256 256)
  lrs=(0.001 0.003 0.001 0.003)
  w=${widths[$j]}; lr=${lrs[$j]}
  python toy.py --method inner $common --lambda-dpp "$ldpp" \
    --slack-hidden "$w" --slack-lr "$lr" --tag "w${w}_lr${lr}_ldpp${ldpp}"
fi
