#!/bin/bash
# hard-collapse probe: amp {0.1,0.2,0.4} x lambda_dpp {0,0.005,0.05,0.5} x
# {baseline,inner} = 24 tasks. m=p=4 dedicated slacks, D=4 kink target.
# usage: sbatch submit_hc.sh   (from this directory)
#SBATCH --job-name=hc_clean
#SBATCH --array=0-11
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/hc_clean_%A_%a.out
#SBATCH -e logs/hc_clean_%A_%a.err

export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment

METHODS=(baseline inner)
LDPPS=(0.005 0.02 0.05)
AMPS=(0.1 0.2)

i=$SLURM_ARRAY_TASK_ID
method=${METHODS[$((i % 2))]}
ldpp=${LDPPS[$(((i / 2) % 3))]}
amp=${AMPS[$((i / 6))]}

cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m 4 --p 4 --identity-a \
  --amp "$amp" --lambda-dpp "$ldpp" --seed 0 --steps 20000 \
  --phi-gain 2 --out-dir results_clean --tag "amp${amp}_ldpp${ldpp}"
