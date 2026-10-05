#!/bin/bash 
#SBATCH --job-name=sota-models
#SBATCH --time=24:00:00                    # Adjust time as needed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G                   # 28GB --> roughly same as GPU (4090: 28GB) 
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=/cluster/scratch/%u/logs/sota_models_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/sota_models_%A_%a.err

#------------------------------------------------------------------------------
# Define parameter arrays for hyperparameter sweep
#------------------------------------------------------------------------------

MODEL_TYPES=("DDPM")
DATA_PERCENTAGES=(5 10 20 40 60 80 100)          # Go through percentages in reverse order: Jobs that take longest are spawned first by scheduler
SEEDS=(101 102 103 104 105 106 107 108 109 110)
SUBSAMPLING_MODE="random"

ALM_GROUP="case-1b"
WANDB_ALMGD_PROJECT="ALM-GD"

#------------------------------------------------------------------------------
# Calculate total number of jobs and self-submit if not in a job array
#------------------------------------------------------------------------------
NUM_MODEL_TYPES=${#MODEL_TYPES[@]}
NUM_DATA_PERCENTAGES=${#DATA_PERCENTAGES[@]}
NUM_SEEDS=${#SEEDS[@]}
TOTAL_JOBS=$((NUM_MODEL_TYPES * NUM_DATA_PERCENTAGES * NUM_SEEDS))

# If this script is not submitted as a job array, submit it as a job array
if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    sbatch --array=1-$TOTAL_JOBS "$0"
    exit
fi

# Create necessary folders on $SCRATCH if they don't exist
mkdir -p "$SCRATCH/logs" "$SCRATCH/datasets" "$SCRATCH/models" "$SCRATCH/wandb/sota_models"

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
# Load User Configuration (WandB API Key, etc.)
#------------------------------------------------------------------------------
if [ -f "$HOME/GLUE/cluster/config.env" ]; then
    source "$HOME/GLUE/cluster/config.env"
fi

# Force all W&B cache to scratch (avoid filling home directory)
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"

#------------------------------------------------------------------------------
# Calculate parameters based on array task ID
#------------------------------------------------------------------------------
TASK_ID_ZERO_BASED=$((SLURM_ARRAY_TASK_ID - 1))

NUM_SEEDS=${#SEEDS[@]}
NUM_DATA_PERCENTAGES=${#DATA_PERCENTAGES[@]}

SEED_INDEX=$((TASK_ID_ZERO_BASED % NUM_SEEDS))
MODEL_TYPE_INDEX=$(((TASK_ID_ZERO_BASED / NUM_SEEDS) % NUM_MODEL_TYPES))
DATA_PERCENTAGE_INDEX=$((TASK_ID_ZERO_BASED / (NUM_SEEDS * NUM_MODEL_TYPES)))

MODEL_TYPE=${MODEL_TYPES[$MODEL_TYPE_INDEX]}
DATA_PERCENTAGE=${DATA_PERCENTAGES[$DATA_PERCENTAGE_INDEX]}
SEED=${SEEDS[$SEED_INDEX]}
WANDB_GROUP="wide-res-case-1b-$DATA_PERCENTAGE"

#------------------------------------------------------------------------------
# Activate the Python virtual environment (uav-genAI-opti)
#------------------------------------------------------------------------------
VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

#------------------------------------------------------------------------------
# Navigate to training script directory
#------------------------------------------------------------------------------
cd "$HOME/GLUE/UAV/II_train_DD_coordination" || { echo "ERROR: Could not cd into training directory"; exit 1; }

#------------------------------------------------------------------------------
# Run the training
#------------------------------------------------------------------------------
echo "Starting Training of SOTA Model ..."
echo "Model Type: $MODEL_TYPE"
echo "Data Percentage: $DATA_PERCENTAGE"
echo "Subsampling Mode: $SUBSAMPLING_MODE"
echo "Seed: $SEED"
echo "ALM Group: $ALM_GROUP"
echo "W&B Group: $WANDB_GROUP"

srun python train.py \
    --model_type "$MODEL_TYPE" \
    --alm_group "$ALM_GROUP" \
    --wandb_dir "$SCRATCH/wandb/sota_models" \
    --data_percentage "$DATA_PERCENTAGE" \
    --subsampling_mode "$SUBSAMPLING_MODE" \
    --seed "$SEED" \
    --wandb_group "$WANDB_GROUP" \
    --wandb_project_alm "$WANDB_ALMGD_PROJECT" \
    --profile \
    --case_name "case_1_b" \
    --latent_dim 4 