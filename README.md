# Forecasting mean arterial pressure six hours ahead

BIOSTAT 664 final project, on the PhysioNet 2019 Sepsis Challenge cohort (two hospitals,
40,336 ICU stays). The model is given a patient's recent hourly MAP, heart rate and respiratory
rate and predicts MAP at each of the next six hours; from that forecast it estimates the
probability that MAP falls below 65 mmHg at some point in those six hours.

The study asks four questions, and each has a figure:

1. does the hyperparameter grid matter?            `performance_analysis/fig1_grid_stability.png`
2. how much history does the model need?           `fig2_rmse_overview.png`
3. does modelling the error correlation help?      `fig5_auprc.png`, `fig6_operating_point.png`
4. does a model trained in one hospital transfer?  `fig7_transfer.png`

## Running it

Everything runs from this folder. Two environments are used:

| environment | used for | note |
|---|---|---|
| `sc` (conda, python 3.10) | everything on CPU | needs `LD_PRELOAD` to the env's own libstdc++ |
| `scgpu` (venv, torch 2.14 + cu126) | the GRU and covariance models | a CUDA build of the same packages |

Both need NumPy, PyTorch, Matplotlib and an IPython kernel registered under the names below.

### Configure once: `map_forecast/env.sh`

**This is the only file another user needs to edit.** It holds every machine-specific value --
interpreter, kernel names, SLURM accounts and partitions, where run output goes -- and every one
of them is overridable from the shell instead, so nothing in the repository has to change:

```bash
export BIOSTAT664_PYTHON=$HOME/.conda/envs/myenv/bin/python
export BIOSTAT664_ACCOUNT_CPU=my_account      # and _GPU, _PARTITION_CPU, _PARTITION_GPU
export BIOSTAT664_RUNS=/somewhere/with/space  # checkpoints, a few GB
```

The three `*.sbatch` scripts and `run_pipeline.sh` all source it, so they stay in step. For a
direct python call on a login node, `source map_forecast/env.sh` first -- it also sets the
`LD_PRELOAD` that lets torch import after matplotlib.

### 0. Data

`data_preprocessing/datasets/physionet2019_model_input.npz` (8 MB) ships with the repository and
is all the modelling code needs. It is the end of a three-step pipeline that is documented, and
reproducible, in `data_preprocessing/README.md`; the raw 313 MB download and the two ~280 MB
intermediate pickles are deliberately not in git.

### 1. Search, in the two masked-MSE notebooks

```bash
cd map_forecast
sbatch --job-name=mlp_masked_mse --export=ALL,NB=mlp_masked_mse run_notebook.sbatch
sbatch --job-name=gru_masked_mse --export=ALL,NB=gru_masked_mse run_notebook_gpu.sbatch
```

32 trials each: 8 sampled points from a 48-point grid, crossed with four history lengths
(6, 12, 18, 24 h). The MLP is faster on CPU; the GRU is about six times faster on a GPU.

### 2. Carry the winner forward

```bash
source env.sh && $BIOSTAT664_PYTHON select_best.py   # writes TRIALS_TO_RUN into the three dependent notebooks
```

Selection is on validation RMSE, one configuration per history length. The error-structure
notebooks are then fitted on exactly those configurations, so a difference between them is
attributable to the error structure rather than to a luckier grid point.

### 3. The error structures

```bash
sbatch --job-name=mlp_gaussian_ar1 --export=ALL,NB=mlp_gaussian_ar1 run_notebook.sbatch
sbatch --job-name=gru_gaussian_ar1 --export=ALL,NB=gru_gaussian_ar1 run_notebook_gpu.sbatch
sbatch --job-name=mlp_gru_per_window_cov --export=ALL,NB=mlp_gru_per_window_cov run_notebook_gpu.sbatch
```

### 4. Score the held-out patients

```bash
$BIOSTAT664_PYTHON score_on_test.py   # every saved checkpoint, on the test split; no retraining
sbatch --job-name=mlp_probability --export=ALL,NB=mlp_probability run_notebook.sbatch
sbatch --job-name=gru_probability --export=ALL,NB=gru_probability run_notebook.sbatch
```

Validation chooses the checkpoint, the configuration and the alarm threshold. Test is only ever
reported. The threshold chosen on validation is applied unchanged to test rather than
re-maximised there.

### 5. The hospital-transfer study

```bash
sbatch --job-name=site_gru_A --export=ALL,BIOSTAT664_TRAIN_SITE=A run_site_gru.sbatch
sbatch --job-name=site_gru_B --export=ALL,BIOSTAT664_TRAIN_SITE=B run_site_gru.sbatch
$BIOSTAT664_PYTHON eval_site_transfer.py <run folder> ...   # probability metrics on test and on the other hospital
```

### 6. The figures

```bash
cd ../performance_analysis
source ../map_forecast/env.sh
"$(dirname "$BIOSTAT664_PYTHON")/jupyter" nbconvert --to notebook --execute \
    --ExecutePreprocessor.kernel_name="$BIOSTAT664_KERNEL_CPU" \
    --output _executed.ipynb search_and_lookback.ipynb
```

`run_pipeline.sh` wires steps 1-4 together as one SLURM dependency chain if you would rather
submit the whole thing at once.

## Where things are

```
data_preprocessing/     the export pipeline, the EDA notebook, and every table and figure from it
map_forecast/           the six models, the search, and the scoring scripts
  env.sh                every machine-specific setting, sourced by all four run scripts
  run_pipeline.sh       steps 1-4 as one SLURM dependency chain
performance_analysis/   one notebook that draws every figure in the report
```

Trial output (checkpoints, per-trial tables, learning curves) is written outside the repository,
to `../final_proj/runs/`, because it runs to hundreds of megabytes. Set `BIOSTAT664_RUNS` to put
it somewhere else. A clone without that folder beside it falls back to `runs/` here.

## Two things worth knowing before reading the numbers

**Hospital A has twice hospital B's event rate** (27.5% against 13.7% of early-warning windows).
AUPRC's floor is the event rate, so AUPRC cannot be compared across the two hospitals; the
transfer figure uses AUROC for that reason, and the within-hospital figures use AUPRC because
hypotension is the minority class there.

**"Early warning" is a subset, not a metric.** It keeps only the windows whose patient is not
already hypotensive at the prediction hour - about 80% of them. Scoring all windows instead
raises AUPRC by roughly 0.15, because predicting that an already-hypotensive patient will be
hypotensive is not a prediction.
