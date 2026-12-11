#!/bin/bash
#SBATCH --job-name=mapfc
#SBATCH --account=kinfai1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.log
# Account and partition above are defaults for submitting this file by hand. run_pipeline.sh
# passes BIOSTAT664_ACCOUNT_CPU / _PARTITION_CPU on the command line, which takes precedence.

cd "$SLURM_SUBMIT_DIR"
source env.sh
srun "$(dirname "$BIOSTAT664_PYTHON")/jupyter" nbconvert --to notebook --execute \
     --output "_executed_$NB.ipynb" \
     --ExecutePreprocessor.kernel_name="$BIOSTAT664_KERNEL_CPU" \
     --ExecutePreprocessor.timeout=43200 "$NB.ipynb"
