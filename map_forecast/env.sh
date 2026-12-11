# Everything machine-specific for the MAP-forecast pipeline, in one place.
#
# Sourced by the three sbatch scripts and by run_pipeline.sh. Every value is overridable from the
# submitting shell, so another user sets what differs on their cluster and changes no other file:
#
#     export BIOSTAT664_PYTHON=$HOME/.conda/envs/myenv/bin/python
#     export BIOSTAT664_ACCOUNT_CPU=my_account
#     ./run_pipeline.sh
#
# The SLURM accounts and partitions in the #SBATCH headers are defaults for submitting a script by
# hand; run_pipeline.sh passes these variables on the command line, where they take precedence.

# The interpreter that owns torch, numpy and matplotlib, and the two Jupyter kernels registered
# against it. The GPU kernel differs from the CPU one only in holding a CUDA build of torch.
: "${BIOSTAT664_PYTHON:=/home/mhanyu/.conda/envs/sc/bin/python}"
: "${BIOSTAT664_KERNEL_CPU:=sc}"
: "${BIOSTAT664_KERNEL_GPU:=scgpu}"

# Two accounts: the class allocation owns the GPUs, the lab allocation the standard partition.
: "${BIOSTAT664_ACCOUNT_CPU:=kinfai1}"
: "${BIOSTAT664_PARTITION_CPU:=standard}"
: "${BIOSTAT664_ACCOUNT_GPU:=biostat664f26s001_class}"
: "${BIOSTAT664_PARTITION_GPU:=gpu}"

# Where the run directories go. Searches write a few GB of checkpoints, so this deliberately sits
# outside the repository; the notebooks fall back to <repo>/runs when the default's parent is
# missing. Unset it and the notebooks resolve it themselves -- it is exported only so that every
# step of one pipeline run agrees on a single location.
: "${BIOSTAT664_RUNS:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/final_proj/runs}"

# conda's libstdc++ is newer than the system one; without this, importing torch after matplotlib
# fails on a GLIBCXX version. Harmless where the system library is already new enough.
: "${LD_PRELOAD:=$(dirname "$(dirname "$BIOSTAT664_PYTHON")")/lib/libstdc++.so.6}"

export BIOSTAT664_PYTHON BIOSTAT664_KERNEL_CPU BIOSTAT664_KERNEL_GPU
export BIOSTAT664_ACCOUNT_CPU BIOSTAT664_PARTITION_CPU
export BIOSTAT664_ACCOUNT_GPU BIOSTAT664_PARTITION_GPU
export BIOSTAT664_RUNS LD_PRELOAD
