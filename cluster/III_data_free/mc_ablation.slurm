#!/bin/bash
#SBATCH --job-name=ablation-study
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=/cluster/scratch/%u/logs/ablation_study_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/ablation_study_%A_%a.err

set -euo pipefail

# -----------------------------------------------------------------------------
# Sweep Configuration
# -----------------------------------------------------------------------------
NUM_SEEDS=2
SEED0=42

# -----------------------------------------------------------------------------

NUM_CONFIGS=8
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

# Factors:
# 1. InnerAdam: OFF vs ON (--dedicated-equality-constraint-optimizer)
# 2. Loss: Huber (default) vs ReLU (--no-constraint-smoothing)
# 3. Tol: Yes (default) vs No (--no-eq-constraint-tolerancing)

# Mapping Config Index to Factors (Binary counting):
# Bit 0: InnerAdam (0=OFF, 1=ON)
# Bit 1: Loss (0=Huber, 1=ReLU)
# Bit 2: Tol (0=Yes, 1=No)

INNER_ADAM=$((CONFIG_IDX % 2))
LOSS_TYPE=$(((CONFIG_IDX / 2) % 2))
TOL_TYPE=$(((CONFIG_IDX / 4) % 2))

if [ "$INNER_ADAM" -eq 1 ]; then
    FLAGS="$FLAGS --dedicated-equality-constraint-optimizer"
    SUFFIX_IA="InnerAdam_ON"
else
    SUFFIX_IA="InnerAdam_OFF"
fi

if [ "$LOSS_TYPE" -eq 1 ]; then
    FLAGS="$FLAGS --no-constraint-smoothing"
    SUFFIX_LOSS="ReLU"
else
    SUFFIX_LOSS="Huber"
fi

if [ "$TOL_TYPE" -eq 1 ]; then
    FLAGS="$FLAGS --no-eq-constraint-tolerancing"
    SUFFIX_TOL="NoTol"
else
    SUFFIX_TOL="Tol"
fi

GROUP_SUFFIX="${SUFFIX_IA}-${SUFFIX_LOSS}-${SUFFIX_TOL}"
WANDB_GROUP="Mode-Collapse-Ablation-${GROUP_SUFFIX}"

echo "Task $IDX (Config $CONFIG_IDX, Seed $CURRENT_SEED)"
echo "Config: $GROUP_SUFFIX"
echo "Flags: $FLAGS"
echo "W&B Group: $WANDB_GROUP"

# -----------------------------------------------------------------------------
# Run the training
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
  --alm-c-cap 500 \
  --lambda-mi-start 8.0 \
  --lambda-mi-end 0.2 \
  --sigma-dpp 0.3 \
  $FLAGS

