#!/bin/bash
# reconstruction grid: find the cell with inner feas=1.0+diverse AND
# baseline feas=1.0+collapsed. gain-2 base, kink hardness.
# amp {0.03,0.05,0.1} x ldpp {0.005,0.01} x steps {20k,40k} x 2 methods = 24
#SBATCH --job-name=recon
#SBATCH --array=0-23
#SBATCH -c 1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH -o logs/recon_%A_%a.out
#SBATCH -e logs/recon_%A_%a.err

export PYTHONUNBUFFERED=1
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6
source venv/bin/activate  # adjust to your environment

METHODS=(baseline inner)
LDPPS=(0.005 0.01)
AMPS=(0.03 0.05 0.1)
STEPS=(20000 40000)

i=$SLURM_ARRAY_TASK_ID
method=${METHODS[$((i % 2))]}
ldpp=${LDPPS[$(((i / 2) % 2))]}
amp=${AMPS[$(((i / 4) % 3))]}
steps=${STEPS[$((i / 12))]}

cd "$SLURM_SUBMIT_DIR"
python toy.py --method "$method" --m 4 --p 4 --identity-a --phi-gain 2 \
  --amp "$amp" --lambda-dpp "$ldpp" --seed 0 --steps "$steps" \
  --out-dir results_recon --tag "amp${amp}_ldpp${ldpp}_st${steps}"
