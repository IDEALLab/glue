#!/bin/bash

#==============================================================================
# HPC Module Loading on ETHZ Euler
#==============================================================================
MODULE_STACK="stack/2024-06"
MODULE_GCC="gcc/12.2.0"
MODULE_PYTHON="python_cuda/3.11.6"
MODULE_CUDA="cuda/12.4.1"
MODULE_GITLFS="git-lfs/3.3.0"

echo "Loading HPC modules..."
module load "$MODULE_STACK"
module load "$MODULE_GCC"
module load "$MODULE_PYTHON"
module load "$MODULE_CUDA"
module load "$MODULE_GITLFS"

#==============================================================================
# Create a Python virtual environment
#==============================================================================
VENV_DIR="$HOME/venv/uav-genAI-opti"
echo
echo "==== Creating a Python virtual environment in $VENV_DIR ===="

if [ ! -f "$VENV_DIR/bin/activate" ]; then
    python -m venv "$VENV_DIR"
    if [ $? -ne 0 ]; then
        echo "ERROR: Virtual environment creation failed."
        exit 1
    fi
else
    echo "Virtual environment already exists at $VENV_DIR."
fi

echo "Activating virtual environment..."
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "Upgrading pip..."
pip install --upgrade pip

#==============================================================================
# Clone Repository
#==============================================================================
REPO_URL="https://github.com/IDEALLab/glue.git"
REPO_NAME="GLUE"
PROJECTS_DIR="$HOME"

echo "==== Cloning repository into $PROJECTS_DIR ===="
mkdir -p "$PROJECTS_DIR"

CLONE_DIR="$PROJECTS_DIR/$REPO_NAME"
if [ ! -d "$CLONE_DIR" ]; then
    echo "Cloning $REPO_NAME into $CLONE_DIR..."
    git clone "$REPO_URL" "$CLONE_DIR"
else
    echo "Directory $CLONE_DIR already exists. Skipping clone."
fi

#==============================================================================
# Install Dependencies
#==============================================================================
echo
cd "$CLONE_DIR" || { echo "ERROR: Could not cd into $CLONE_DIR"; exit 1; }

echo "==== Installing torch 2.6 for Linux Cuda 12.4 ===="
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo
echo "==== Installing requirements ===="
pip install -r requirements.txt

#==============================================================================
# Verification and Model Download
#==============================================================================
echo
echo "==== Running setup + functionality tests===="
python utils/test_setup.py
if [ $? -ne 0 ]; then
    echo "WARNING: Setup verification failed. Please check the output above."
fi

python utils/test_functionality.py
if [ $? -ne 0 ]; then
    echo "WARNING: Functionality tests failed. Please check the output above."
fi

echo
echo "Done. venv: $VENV_DIR, repo: $CLONE_DIR"
