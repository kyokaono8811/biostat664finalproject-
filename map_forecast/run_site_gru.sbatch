#!/bin/bash
#SBATCH --job-name=site_gru_lb18
#SBATCH --account=biostat664f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:40:00
#SBATCH --output=%x-%j.log

# The A -> B protocol: train and select inside Hospital A, score the whole of Hospital B.
export BIOSTAT664_SCHEMES=site
export BIOSTAT664_TRAIN_SITE=${BIOSTAT664_TRAIN_SITE:-A}
export BIOSTAT664_ARCHITECTURES=gru
# One configuration, the same in both hospitals: GRU with the per-window covariance at the 18 h
# lookback, on the grid point the pooled masked-MSE search chose. Nothing is searched here, so
# the only thing that differs between the two directions is which hospital supplied the data.
export BIOSTAT664_TRIALS=gru-site-masked-lb18-256x128-do0.1-lr0.0003-wd0.001
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
srun "$(dirname "$BIOSTAT664_PYTHON")/jupyter" nbconvert --to notebook --execute \
     --output "_site_gru_per_window_cov.ipynb" \
     --ExecutePreprocessor.kernel_name="$BIOSTAT664_KERNEL_GPU" --ExecutePreprocessor.timeout=43200 \
     mlp_gru_per_window_cov.ipynb
