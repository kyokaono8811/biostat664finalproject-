#!/bin/bash
#SBATCH --job-name=mapfc
#SBATCH --account=kinfai1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.log

export LD_PRELOAD=/home/mhanyu/.conda/envs/sc/lib/libstdc++.so.6
export BIOSTAT664_HOSPITAL_A=/scratch/kinfai_root/kinfai0/mhanyu/biostats664/final_proj/datasets/training/training_setA
export BIOSTAT664_HOSPITAL_B=/scratch/kinfai_root/kinfai0/mhanyu/biostats664/final_proj/datasets/training/training_setB
cd "$SLURM_SUBMIT_DIR"
srun /home/mhanyu/.conda/envs/sc/bin/jupyter nbconvert --to notebook --execute \
     --output "_executed_$NB.ipynb" \
     --ExecutePreprocessor.kernel_name=sc --ExecutePreprocessor.timeout=43200 "$NB.ipynb"
