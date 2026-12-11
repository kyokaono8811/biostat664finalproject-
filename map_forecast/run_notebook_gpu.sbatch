#!/bin/bash
#SBATCH --job-name=mapfc-gpu
#SBATCH --account=biostat664f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.log

# cuDNN's GRU is only deterministic with a fixed cuBLAS workspace, so this is set before the
# kernel starts rather than inside the notebook.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_PRELOAD=/home/mhanyu/.conda/envs/sc/lib/libstdc++.so.6
export BIOSTAT664_HOSPITAL_A=/scratch/kinfai_root/kinfai0/mhanyu/biostats664/final_proj/datasets/training/training_setA
export BIOSTAT664_HOSPITAL_B=/scratch/kinfai_root/kinfai0/mhanyu/biostats664/final_proj/datasets/training/training_setB
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun /home/mhanyu/.conda/envs/sc/bin/jupyter nbconvert --to notebook --execute \
     --output "_executed_$NB.ipynb" \
     --ExecutePreprocessor.kernel_name=scgpu --ExecutePreprocessor.timeout=43200 "$NB.ipynb"
