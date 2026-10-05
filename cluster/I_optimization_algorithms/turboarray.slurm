#!/bin/bash
#SBATCH --job-name=bo-turbo-array
#SBATCH --time=24:00:00                    # Adjust time as needed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1500
#SBATCH --array=1-200                       # Run 40 jobs (adjust number as needed)
#SBATCH --output=/cluster/scratch/%u/logs/optimize_bayesopt_turbo_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/optimize_bayesopt_turbo_%A_%a.err

# note: bayesopt runs on cpu, so we do not request any GPUs

# Create necessary folders on $SCRATCH if they don't exist
mkdir -p "$SCRATCH/logs"
mkdir -p "$SCRATCH/datasets"
mkdir -p "$SCRATCH/models"
mkdir -p "$SCRATCH/wandb/turbo_bayesopt"

#------------------------------------------------------------------------------
# Load User Configuration (WandB API Key, etc.)
#------------------------------------------------------------------------------
if [ -f "$HOME/GLUE/cluster/config.env" ]; then
    source "$HOME/GLUE/cluster/config.env"
fi

# Force all W&B cache to scratch (avoid filling home directory)
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"

#------------------------------------------------------------------------------
# Load modules
#------------------------------------------------------------------------------
module purge
module load stack/2024-06
module load gcc/12.2.0
module load python/3.11.6
module load eth_proxy

#------------------------------------------------------------------------------
# Activate the Python virtual environment (uav-genAI-opti)
#------------------------------------------------------------------------------
VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

#------------------------------------------------------------------------------
# Navigate to training script directory
#------------------------------------------------------------------------------
cd "$HOME/GLUE/UAV/I_turbo_igd" || { echo "ERROR: Could not cd into training directory"; exit 1; }

#------------------------------------------------------------------------------
# Run the training
#------------------------------------------------------------------------------
echo "Starting TURBO bayesian optimization for case B (job $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT)..."

srun python optimize.py \
    --wandb-dir "$SCRATCH/wandb/turbo_bayesopt" \
    --seed $((SLURM_ARRAY_TASK_ID + 0)) \
    --wing2-lift-fixed \
    --epochs 8000 \
    --case-name "case_1_b" \
    --wandb-group "case-1b"