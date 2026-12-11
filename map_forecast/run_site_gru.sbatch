#!/bin/bash
#SBATCH --job-name=site_gru_lb18
#SBATCH --account=biostat664f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.log

# The A -> B protocol: train and select inside Hospital A, score the whole of Hospital B.
export BIOSTAT664_SCHEMES=site
export BIOSTAT664_TRAIN_SITE=${BIOSTAT664_TRAIN_SITE:-A}
export BIOSTAT664_ARCHITECTURES=gru
# the full grid inside this hospital: 8 sampled points x 4 lookbacks. Each hospital picks its
# own configuration on its own validation patients, which is what a deployment there would do;
# the held-out test patients and the whole other hospital are then scored with it.
export BIOSTAT664_ALL_TRIALS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_PRELOAD=/home/mhanyu/.conda/envs/sc/lib/libstdc++.so.6
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun /home/mhanyu/.conda/envs/sc/bin/jupyter nbconvert --to notebook --execute \
     --output "_site_gru_per_window_cov.ipynb" \
     --ExecutePreprocessor.kernel_name=scgpu --ExecutePreprocessor.timeout=43200 \
     mlp_gru_per_window_cov.ipynb
