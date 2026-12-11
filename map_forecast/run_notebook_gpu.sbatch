#!/bin/bash
#SBATCH --job-name=mapfc-gpu
#SBATCH --account=biostat664f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.log
# See run_notebook.sbatch on the account/partition defaults.

cd "$SLURM_SUBMIT_DIR"
source env.sh
# cuDNN's GRU is only deterministic with a fixed cuBLAS workspace, so this is set before the
# kernel starts rather than inside the notebook.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi --query-gpu=name,memory.total --format=csv
srun "$(dirname "$BIOSTAT664_PYTHON")/jupyter" nbconvert --to notebook --execute \
     --output "_executed_$NB.ipynb" \
     --ExecutePreprocessor.kernel_name="$BIOSTAT664_KERNEL_GPU" \
     --ExecutePreprocessor.timeout=43200 "$NB.ipynb"
