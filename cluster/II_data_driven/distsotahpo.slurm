#!/bin/bash
#SBATCH --job-name=hpo-dist
#SBATCH -p normal
#SBATCH --time=120:00:00                    # Adjust time as needed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G
#SBATCH --output=/cluster/scratch/%u/logs/sota_hpo_dist_%j.out
#SBATCH --error=/cluster/scratch/%u/logs/sota_hpo_dist_%j.err

#------------------------------------------------------------------------------
# Load modules
#------------------------------------------------------------------------------
module purge
module load stack/2024-06
module load gcc/12.2.0
module load python_cuda/3.11.6
module load cuda/12.4.1
module load eth_proxy

#------------------------------------------------------------------------------
# Activate the Python virtual environment (uav-genAI-opti)
#------------------------------------------------------------------------------
VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

#------------------------------------------------------------------------------
# Load User Configuration (WandB API Key, etc.)
#------------------------------------------------------------------------------
if [ -f "$HOME/GLUE/cluster/config.env" ]; then
    source "$HOME/GLUE/cluster/config.env"
fi

# Force all W&B cache to scratch (avoid filling home directory)
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"

cd "$HOME/GLUE/UAV/II_train_DD_coordination" || { echo "ERROR: Could not cd into training directory"; exit 1; }

python hpo_ax.py \
  --model_type "cVAE" \
  --architecture "wide-res" \
  --alm_group "case-1b" \
  --data_perc_list "(100)" \
  --wandb_group "hpo-cvae-wide-res" \
  --wandb_dir "$SCRATCH/wandb/sota_hpo" \
  --trials 50 --seed0 100 \
  --num_sobol_trials 35 --n_seeds 4 \
  --result_dir "$SCRATCH/sota_hpo_results" \
  --slurm_opts "--time=04:00:00 --cpus-per-task=4 --mem-per-cpu=4G" \
  --worker_resource_sobol 'rtx_4090' --worker_resource_bayesopt 'rtx_4090'