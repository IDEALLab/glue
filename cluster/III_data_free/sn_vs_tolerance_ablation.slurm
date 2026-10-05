#!/bin/bash
#SBATCH --job-name=sn-tol-abl
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7G
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=/cluster/scratch/%u/logs/sn_tol_ablation/sn_tol_%A_%a.out
#SBATCH --error=/cluster/scratch/%u/logs/sn_tol_ablation/sn_tol_%A_%a.err

# Spectral normalization (on/off) x equality-tolerance multiplier, 10 seeds each.
# Same hyperparameters as sn_ablation.slurm.

set -euo pipefail

# -----------------------------------------------------------------------------
# Sweep Configuration
# -----------------------------------------------------------------------------
NUM_SEEDS=10
SEED0=42

TOL_MULTIPLIERS=(0.5)
NUM_TOL=${#TOL_MULTIPLIERS[@]}

# 2 SN configs x NUM_TOL tolerance levels
NUM_CONFIGS=$((2 * NUM_TOL))
TOTAL_JOBS=$((NUM_CONFIGS * NUM_SEEDS))

# -----------------------------------------------------------------------------
# Auto-submit as array if not already in one
# -----------------------------------------------------------------------------
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "Submitting job array 0-$((TOTAL_JOBS-1)) ..."
  exec sbatch --array=0-"$((TOTAL_JOBS-1))" "$0"
fi

# -----------------------------------------------------------------------------
# Create necessary folders
# -----------------------------------------------------------------------------
mkdir -p "/cluster/scratch/$USER/logs/sn_tol_ablation" \
         "/cluster/scratch/$USER/wandb/coordination_model"

# -----------------------------------------------------------------------------
# Modules + venv
# -----------------------------------------------------------------------------
module purge
module load stack/2024-06
module load gcc/12.2.0
module load python_cuda/3.11.6
module load cuda/12.4.1
module load eth_proxy

VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

if [ -f "$HOME/GLUE/cluster/config.env" ]; then
    source "$HOME/GLUE/cluster/config.env"
fi

export WANDB_CACHE_DIR="/cluster/scratch/$USER/.cache/wandb"
export WANDB_PROJECT="SN_vs_tolerance_ablation"
export PYTHONUNBUFFERED=1

cd "$HOME/GLUE/UAV/III_train_DF_coordination" || exit 1

# -----------------------------------------------------------------------------
# Decode array index -> (SN, tol_multiplier, seed)
# -----------------------------------------------------------------------------
IDX=$SLURM_ARRAY_TASK_ID
CONFIG_IDX=$((IDX / NUM_SEEDS))
SEED_OFFSET=$((IDX % NUM_SEEDS))
CURRENT_SEED=$((SEED0 + SEED_OFFSET))

SN_IDX=$((CONFIG_IDX / NUM_TOL))
TOL_IDX=$((CONFIG_IDX % NUM_TOL))
TOL_MULT=${TOL_MULTIPLIERS[$TOL_IDX]}

SN_FLAGS=""
SN_LABEL="SN_ON"
if [ "$SN_IDX" -eq 1 ]; then
    SN_FLAGS="--no-fuselage-spectral-normalization"
    SN_LABEL="SN_OFF"
fi

WANDB_GROUP="SN_tol_ablation-${SN_LABEL}-tol_${TOL_MULT}x"

echo "=== SN_vs_tolerance_ablation ==="
echo "Task $IDX: SN=$SN_LABEL, tol_mult=${TOL_MULT}x, seed=$CURRENT_SEED"
echo "W&B Group: $WANDB_GROUP"

# -----------------------------------------------------------------------------
# Run training
# Hyperparams match original SN ablation. Legacy flags for comparability.
# Set SMOKETEST_EPOCHS env var to override (e.g. sbatch --export=ALL,SMOKETEST_EPOCHS=2)
# -----------------------------------------------------------------------------
EPOCHS=${SMOKETEST_EPOCHS:-2500}

srun python train.py \
  --epochs "$EPOCHS" \
  --wandb-dir "/cluster/scratch/$USER/wandb/coordination_model" \
  --seed "$CURRENT_SEED" \
  --sampling-mode "latin_hypercube" \
  --weights-mode "pooled_ALM" \
  --batchsize 1296 \
  --wandb-group "$WANDB_GROUP" \
  --alm-c-cap 5.0 \
  --lambda-mi-start 8.0 \
  --lambda-mi-end 0.2 \
  --sigma-dpp 0.3 \
  --eq-tol-multiplier "$TOL_MULT" \
  --legacy-cargo-mass \
  --legacy-box-placement \
  --legacy-fuselage-norm-params \
  $SN_FLAGS
