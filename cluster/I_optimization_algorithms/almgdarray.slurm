#!/bin/bash
#SBATCH --job-name=alm-gd
#SBATCH --time=04:00:00                    # Adjust time as needed
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --output=/cluster/scratch/%u/logs/alm_optimizer_%A_%a_%t.out
#SBATCH --error=/cluster/scratch/%u/logs/alm_optimizer_%A_%a_%t.err
#SBATCH --array=301-405                   # Run 100 jobs, each with 100 tasks, for 10000 total runs
#SBATCH --mail-type=END,FAIL              # notify when finished or if it fails
#SBATCH --mail-user=<SET USER MAIL>

# note: this script runs on cpu, so we do not request any GPUs

# Create necessary folders on $SCRATCH if they don't exist
mkdir -p "$SCRATCH/logs"
mkdir -p "$SCRATCH/datasets"
mkdir -p "$SCRATCH/models"
mkdir -p "$SCRATCH/wandb/alm_gd"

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
module load eth_proxy

#------------------------------------------------------------------------------
# Set WANDB environment variables
#------------------------------------------------------------------------------
# make sure to set wandb api key and entity in the cluster environment variables
export WANDB_PROJECT="ALM-GD"

#------------------------------------------------------------------------------
# Activate the Python virtual environment (uav-genAI-opti)
#------------------------------------------------------------------------------
VENV_DIR="$HOME/venv/uav-genAI-opti"
source "$VENV_DIR/bin/activate"

#------------------------------------------------------------------------------
# Navigate to training script directory
#------------------------------------------------------------------------------
cd "$HOME/GLUE/UAV/I_alm_gd" || { echo "ERROR: Could not cd into training directory"; exit 1; }

# per-task log dir
BASE_RUN_DIR="$SCRATCH/alm_gd_runs/job_${SLURM_JOB_ID}/array_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$BASE_RUN_DIR"

#------------------------------------------------------------------------------
# Run the training in parallel
#------------------------------------------------------------------------------
echo "Starting ALM Gradient Descent with $SLURM_NTASKS tasks..."

for i in $(seq 0 $(($SLURM_NTASKS - 1))); do
    # Calculate a unique seed for each task across all array jobs
    SEED=$(( ($SLURM_ARRAY_TASK_ID - 1) * $SLURM_NTASKS + i + 1 ))

    RUN_DIR="$BASE_RUN_DIR/task_${i}_seed_${SEED}"
    mkdir -p "$RUN_DIR"


    # Launch one python process per task in the background
    # srun ensures that each process is placed on a separate allocated CPU
    srun --ntasks=1 --exclusive \
            --output="$RUN_DIR/stdout.log" \
            --error="$RUN_DIR/stderr.log" \
            python optimize.py \
            --case-name "case_2_b" \
            --seed "$SEED" \
            --wandb-dir "$SCRATCH/wandb/alm_gd" \
            --wing2-lift-fixed \
            --init-sampling "sobol" \
            --batchsize 5 \
            --max-epochs 10000 \
            --lr_primal "2e-3" \
            --gamma "1e-2" \
            --grad-clip -1 \
            --lr-decay 0.99 \
            --c_cap -1 \
            --profile-flops \
            --profile-duration 1 \
            --profile-start-epoch 100 \
            --patience 50 \
            --min-delta 0.02 \
            --disable-grad-logging \
            --wandb-group "case-2b" &
    done

# Wait for all backgrounded srun processes to finish
wait

echo "All tasks completed."
