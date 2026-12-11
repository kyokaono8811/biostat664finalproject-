#!/bin/bash
# The whole study as one dependency chain, split across the hardware each part actually wants.
#
#   MLP work stays on the standard partition. The flat model is a single matmul over a table that
#   already fits in cache, and the smoke run was faster there than on a GPU once CUDA start-up and
#   the host-side table build are counted.
#
#   GRU work goes to a GPU. Twelve sequential timesteps over ~900,000 windows is the one part of
#   this study that a CPU cannot keep up with.
#
#   The probability notebooks have no device handling and run wholly on the host, so they stay on
#   the standard partition.
#
# A step runs only if what it needs finished cleanly (afterok), so a failure stops the chain
# rather than feeding half-written results forward. A search that is already running is reused
# instead of being submitted twice.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh

# only a job that is pending or actually running counts as reusable - a job in CANCELLED or
# COMPLETING state would otherwise be adopted as a dependency that can never satisfy afterok
running() { squeue -u "$USER" -h -n "$1" -t PENDING,RUNNING -o "%i" | head -1; }

cpu() {   # cpu <notebook> [extra sbatch args]
  sbatch --parsable --job-name="$1" --export=ALL,NB="$1" \
         --account="$BIOSTAT664_ACCOUNT_CPU" --partition="$BIOSTAT664_PARTITION_CPU" \
         "${@:2}" run_notebook.sbatch
}
gpu() {   # gpu <notebook> [extra sbatch args]
  sbatch --parsable --job-name="$1" --export=ALL,NB="$1" \
         --account="$BIOSTAT664_ACCOUNT_GPU" --partition="$BIOSTAT664_PARTITION_GPU" \
         "${@:2}" run_notebook_gpu.sbatch
}
reuse_or() {   # reuse_or <notebook> <cpu|gpu> [extra args]
  local id; id=$(running "$1")
  if [ -n "$id" ]; then echo "$id"; else "$2" "$1" "${@:3}"; fi
}

A=$(reuse_or mlp_masked_mse cpu --time=6:00:00)
B=$(reuse_or gru_masked_mse gpu --time=8:00:00)
echo "1  search           mlp(cpu)=$A   gru(gpu)=$B"

C=$(sbatch --parsable --job-name=select_best \
    --account="$BIOSTAT664_ACCOUNT_CPU" --partition="$BIOSTAT664_PARTITION_CPU" \
    --cpus-per-task=1 --mem=4G --time=0:10:00 --output=select_best-%j.log \
    --dependency=afterok:"$A":"$B" \
    --wrap="cd $PWD; source env.sh; \$BIOSTAT664_PYTHON -u select_best.py")
echo "2  select           $C"

D=$(cpu mlp_gaussian_ar1       --time=2:00:00 --dependency=afterok:"$C")
E=$(gpu gru_gaussian_ar1       --time=2:00:00 --dependency=afterok:"$C")
# this one fits both architectures, so it follows the slower of the two
F=$(gpu mlp_gru_per_window_cov --time=6:00:00 --dependency=afterok:"$C")
echo "3  error structure  mlp-ar1(cpu)=$D   gru-ar1(gpu)=$E   per-window(gpu)=$F"

# each probability notebook reads both of its architecture's arms: the MSE search and the AR(1) fit
G=$(cpu mlp_probability --time=3:00:00 --dependency=afterok:"$A":"$D")
H=$(cpu gru_probability --time=3:00:00 --dependency=afterok:"$B":"$E")
echo "4  probability      mlp(cpu)=$G   gru(cpu)=$H"

echo "$A $B $C $D $E $F $G $H" > .pipeline_jobs
printf '\nchain: %s %s -> %s -> %s %s %s -> %s %s\n' "$A" "$B" "$C" "$D" "$E" "$F" "$G" "$H"
