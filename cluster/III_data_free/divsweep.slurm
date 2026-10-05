#!/bin/bash
#SBATCH --job-name=coordination-train-array
#SBATCH --time=01:00:00                  # Adjust as needed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G                 # Total ~28G
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=/cluster/scratch/%u/logs/uav_coordination_train_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/uav_coordination_train_%A_%a.err

set -euo pipefail

# -----------------------------------------------------------------------------
# Sweep configuration
# -----------------------------------------------------------------------------
PERF_VALUES=(0.1)             # lambda-performance
DPP_VALUES=(0.2 0.4 0.8 1 2 5 10)  # lambda-dpp
SEEDS=(6 7 8 9 10)

NUM_PERF=${#PERF_VALUES[@]}
NUM_DPP=${#DPP_VALUES[@]}
NUM_SEEDS=${#SEEDS[@]}
TOTAL_JOBS=$((NUM_PERF * NUM_DPP * NUM_SEEDS))

# -----------------------------------------------------------------------------
# Auto-submit as an array if not already in one
# -----------------------------------------------------------------------------
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "Submitting job array 1-${TOTAL_JOBS} ..."
  exec sbatch --array=1-"$TOTAL_JOBS" "$0"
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
# Map array index -> (perf, dpp, seed)
# -----------------------------------------------------------------------------
IDX=$((SLURM_ARRAY_TASK_ID - 1))    # 0..(TOTAL_JOBS-1)

SEED_IDX=$(( IDX % NUM_SEEDS ))
COMBO=$(( IDX / NUM_SEEDS ))        # 0..(NUM_PERF*NUM_DPP-1)

PERF_IDX=$(( COMBO / NUM_DPP ))     # 0..(NUM_PERF-1)
DPP_IDX=$(( COMBO % NUM_DPP ))      # 0..(NUM_DPP-1)

SEED="${SEEDS[$SEED_IDX]}"
LAMBDAOPT="${PERF_VALUES[$PERF_IDX]}"
LAMBDADIV="${DPP_VALUES[$DPP_IDX]}"
WANDB_GROUP="1b-no-custom-init-${LAMBDAOPT}-div-x${LAMBDADIV}"

# Check if this is the first seed (for visualization generation)
FIRST_SEED="${SEEDS[0]}"
VIS_FLAGS=""
if [ "$SEED" -eq "$FIRST_SEED" ]; then
  # VIS_FLAGS="--evogrid --evogrid-interval 25 --video --gridplot"
  VIS_FLAGS=""                                                                            # currently disabled - using empty string
  echo "First seed detected - will generate evolution grid, video, and grid plots"
fi

echo "Task ${SLURM_ARRAY_TASK_ID}/${TOTAL_JOBS}"
echo "seed=${SEED} | lambda-performance=${LAMBDAOPT} | lambda-dpp=${LAMBDADIV}"
echo "W&B group: ${WANDB_GROUP}"

# -----------------------------------------------------------------------------
# Run the training
# -----------------------------------------------------------------------------
srun python train.py \
  --wandb-dir "$SCRATCH/wandb/coordination_model" \
  --seed "$SEED" \
  --case-name "case_1_b" \
  --zj-dim 4 \
  --sampling-mode "latin_hypercube" \
  --weights-mode "hypercube_ALM" \
  --batchsize 1296 \
  --dpp-method "x" --sigma-dpp 0.5 \
  --epochs 2500 \
  --lambda-dpp "$LAMBDADIV" \
  --lambda-wing-dpp 0.0 \
  --lambda-internals-dpp-start 0 --lambda-internals-dpp-end 0.0 \
  --lambda-fuselage-dpp 0.0 \
  --lambda-performance "$LAMBDAOPT" \
  --lambda-mi-start 0 --lambda-mi-end 0.0 \
  --alm-gamma "5e-3" \
  --alm-c-cap "500" \
  --base-lr "1e-3" --exp-lr-decay "0.999" \
  --dedicated-equality-constraint-optimizer \
  --wandb-group "$WANDB_GROUP" \
  $VIS_FLAGS
