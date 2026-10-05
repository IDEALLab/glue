#!/bin/bash
#SBATCH --job-name=sn-ablation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=/cluster/scratch/%u/logs/sn_ablation_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/sn_ablation_%A_%a.err

set -euo pipefail

# -----------------------------------------------------------------------------
# Sweep Configuration
# -----------------------------------------------------------------------------
NUM_SEEDS=2
SEED0=42

# -----------------------------------------------------------------------------

NUM_CONFIGS=4
TOTAL_JOBS=$((NUM_CONFIGS * NUM_SEEDS))

# -----------------------------------------------------------------------------
# Auto-submit as an array if not already in one
# -----------------------------------------------------------------------------
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "Submitting job array 0-$((TOTAL_JOBS-1)) ..."
  exec sbatch --array=0-"$((TOTAL_JOBS-1))" "$0"
fi

# -----------------------------------------------------------------------------
# Create necessary folders on $SCRATCH
# -----------------------------------------------------------------------------
mkdir -p "$SCRATCH/logs" "$SCRATCH/datasets" "$SCRATCH/models" "$SCRATCH/wandb/coordination_model"

# -----------------------------------------------------------------------------
# Load modules
# -----------------------------------------------------------------------------
module purge
module load stack/2024-06
module load gcc/12.2.0
module load python_cuda/3.11.6
module load cuda/12.4.1
module load eth_proxy

# -----------------------------------------------------------------------------
# Activate the Python virtual environment (uav-genAI-opti)
# -----------------------------------------------------------------------------
VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

# -----------------------------------------------------------------------------
# Load User Configuration (WandB API Key, etc.)
#------------------------------------------------------------------------------
if [ -f "$HOME/GLUE/cluster/config.env" ]; then
    source "$HOME/GLUE/cluster/config.env"
fi

# Force all W&B cache to scratch (avoid filling home directory)
export WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"

# -----------------------------------------------------------------------------
# Navigate to training script directory
# -----------------------------------------------------------------------------
cd "$HOME/GLUE/UAV/III_train_DF_coordination" || { echo "ERROR: Could not cd into training directory"; exit 1; }

# -----------------------------------------------------------------------------
# Configure Sweep
# -----------------------------------------------------------------------------
IDX=$SLURM_ARRAY_TASK_ID
CONFIG_IDX=$((IDX / NUM_SEEDS))
SEED_OFFSET=$((IDX % NUM_SEEDS))
CURRENT_SEED=$((SEED0 + SEED_OFFSET))

FLAGS=""
GROUP_SUFFIX=""

# 4 Configs:
# 0: SN ON, InnerAdam OFF
# 1: SN OFF, InnerAdam OFF
# 2: SN ON, InnerAdam ON
# 3: SN OFF, InnerAdam ON

if [ "$CONFIG_IDX" -eq 0 ]; then
    # Default: SN ON (default), InnerAdam OFF (default)
    FLAGS=""
    GROUP_SUFFIX="SN_ON-InnerAdam_OFF"
elif [ "$CONFIG_IDX" -eq 1 ]; then
    # SN OFF, InnerAdam OFF
    FLAGS="--no-fuselage-spectral-normalization"
    GROUP_SUFFIX="SN_OFF-InnerAdam_OFF"
elif [ "$CONFIG_IDX" -eq 2 ]; then
    # SN ON, InnerAdam ON
    FLAGS="--dedicated-equality-constraint-optimizer"
    GROUP_SUFFIX="SN_ON-InnerAdam_ON"
elif [ "$CONFIG_IDX" -eq 3 ]; then
    # SN OFF, InnerAdam ON
    FLAGS="--no-fuselage-spectral-normalization --dedicated-equality-constraint-optimizer"
    GROUP_SUFFIX="SN_OFF-InnerAdam_ON"
else
    echo "Error: Config index $CONFIG_IDX out of bounds (0-3)"
    exit 1
fi

WANDB_GROUP="SN-Ablation-${GROUP_SUFFIX}"

echo "Task $IDX (Config $CONFIG_IDX, Seed $CURRENT_SEED)"
echo "Config: $GROUP_SUFFIX"
echo "Flags: $FLAGS"
echo "W&B Group: $WANDB_GROUP"

# -----------------------------------------------------------------------------
# Run the training
# Using default hyperparameters from train.py where possible
# Specifying only required arguments:
# --sampling-mode, --weights-mode, --batchsize
# -----------------------------------------------------------------------------
# Legacy mode flags for reproducing earlier experiments:
#   --legacy-cargo-mass              Required before Oct 9, 2025 (cargo mass range [10,200] -> [50,200] kg)
#   --legacy-box-placement           Required before Oct 5, 2025 (box placement margin 0.02m -> 7.5% relative)
#   --legacy-fuselage-norm-params    Required before Dec 15, 2025 (fuselage norm params regenerated with different split)
srun python train.py \
  --wandb-dir "$SCRATCH/wandb/coordination_model" \
  --seed "$CURRENT_SEED" \
  --sampling-mode "latin_hypercube" \
  --weights-mode "pooled_ALM" \
  --batchsize 1296 \
  --wandb-group "$WANDB_GROUP" \
  --alm-c-cap 5.0 \
  --lambda-mi-start 8.0 \
  --lambda-mi-end 0.2 \
  --sigma-dpp 0.3 \
  $FLAGS
