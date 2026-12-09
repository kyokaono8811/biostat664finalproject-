# MLP baseline — will MAP fall below 65 mmHg in the next 6 hours?

Depends on [`../data_preprocessing`](../data_preprocessing): both scripts import
`physionet_data.py` from there and read `datasets/physionet2019_model_input.npz`, so run that
pipeline first (its README has the download commands and the run order).

```bash
export LD_PRELOAD=/home/mhanyu/.conda/envs/sc/lib/libstdc++.so.6   # torch before pandas breaks pandas
SC=/home/mhanyu/.conda/envs/sc/bin/python

$SC train_mlp.py --budget 8 --epochs 25            # stage 1: strategy x hyperparameters  (~50 min)
$SC train_mlp.py --study-lookback 2,4,6,8,12       # stage 2: window length               (~31 min)
$SC final_eval.py                                  # final model + threshold metrics      (~4 min)
$SC train_mlp.py --smoke --budget 2 --epochs 4     # dry run on 1/10 of patients          (~30 s)
```

Timings are for a single CPU core.

## How the MLP sees the data

An MLP has no notion of time, so each **forecast origin** (MAP measured now, patient not already
below 65, all six future hours measured) becomes one row: the last `lookback` hours of every
channel flattened, plus the static block and a `history` feature saying how much of the window was
real. 533,158 training rows from 27,945 patients; the split is still by patient.

## Selected hyperparameters, and how each was selected

**Every one of these was chosen on the validation split, never on test.** Test was scored once
per strategy at the end of stage 1, and once more for the final model.

| hyperparameter | value | selected how |
|---|---|---|
| feature set | **MAP, HR, Resp + age, sex, ICULOS**, no hospital label | **decided, not searched** (see `../data_preprocessing/NOTES_setAB_and_preprocessing.md` §4) |
| missing-data strategy | **`masked`** | stage 1: best validation AUPRC of the three; it also imputes nothing |
| hidden layers | **256 × 128**, ReLU | stage 1: 8 configurations sampled from a 48-point grid (seed 123) |
| dropout | **0.3** | stage 1 |
| optimiser | **AdamW**, lr **3e-4**, weight decay **1e-3** | stage 1 |
| lookback window | **12 h** (hours t−11 … t) | **stage 2**: `--study-lookback 2,4,6,8,10,12 --features no_bp`, highest validation AUPRC of the six |
| input width | **123** = 12 h × 10 channels + 2 static + 1 history | follows from the above |
| decision threshold | **0.315** | `final_eval.py`: maximises F1 on validation |
| loss | binary cross-entropy (`BCEWithLogitsLoss`) | fixed — it *is* cross-entropy for a binary label, computed from logits for numerical stability |
| batch size | 1024 | fixed |
| early stopping | validation AUPRC, patience 4 | fixed; the chosen model ran 20 epochs |
| split | 70/15/15 by patient, seed 123, stratified on site × ever-hypotensive | fixed |
| forecast horizon | 6 h (t+1 … t+6), event = MAP < 65 at any of them | fixed by the task |

## Results

**The three missing-data strategies are indistinguishable.** Best-to-best gap 0.0039 validation
AUPRC, against a 0.0037 spread from merely changing hyperparameters within one strategy:

| strategy | features | val AUPRC | test AUPRC |
|---|---|---|---|
| masked | 131 | 0.5836 | 0.5891 |
| ffill | 51 | 0.5798 | 0.5855 |
| median | 51 | 0.5798 | 0.5841 |

The 80 extra mask / time-since-last channels bought nothing measurable. Hyperparameters barely
mattered either: all 24 runs landed between 0.576 and 0.584.

**Window length helps with strongly diminishing returns** (`mlp_lookback.png`): 2 → 6 h is worth
+0.026 validation AUPRC, 6 → 8 h is +0.0035 and 8 → 12 h is +0.0018 — the last two are at or below
the hyperparameter noise floor.

**Final model** (`final_model.json`, weights in `final_model.pt`), test set, threshold 0.328:

| | precision | recall | F1 | accuracy | AUPRC | AUROC |
|---|---|---|---|---|---|---|
| pooled | 0.505 | 0.674 | 0.577 | 0.780 | 0.585 | 0.829 |
| set A | 0.538 | 0.725 | 0.618 | 0.734 | 0.628 | 0.807 |
| set B | 0.426 | 0.557 | 0.483 | 0.830 | 0.477 | 0.828 |

Event rate is 0.223 pooled, so AUPRC 0.585 is a **2.6× lift** over chance.

**Reading the per-hospital numbers.** The two hospitals differ twofold in event rate (29.7% vs
14.2%), so precision, F1 and AUPRC are not directly comparable between them — precision is bounded
by the base rate and AUPRC's floor *is* the base rate. Discrimination is compared with AUROC
instead, and on it set B scores **higher** (0.828 vs 0.807) despite lower precision, recall and F1.
Choosing a separate threshold inside each hospital does not close the gap (set B F1 0.483 → 0.482),
which is the evidence that the difference is the base rate rather than the model.

**Accuracy is the weakest of the four metrics here.** 77.7% of test origins are negative, so
"never raise an alarm" scores 0.777 pooled, against this model's 0.780. 80% of the accuracy comes
from correctly predicting the quiet hours. Quote it next to the 0.777, or lean on F1 and AUPRC.

## Files

| file | what |
|---|---|
| `train_mlp.py` | both search stages, metrics, figures |
| `final_eval.py` | retrains the chosen configuration, picks the threshold, writes the radar plot |
| `mlp_results.csv` / `.png` | stage 1: every configuration × strategy |
| `mlp_lookback.csv` / `.png` | stage 2: validation AUPRC against window length |
| `mlp_best.json`, `mlp_lookback.json` | the winners each stage selected |
| `final_model.json` / `.pt` | final hyperparameters, metrics, and weights |
| `final_metrics.png` | precision / F1 / accuracy / recall, per hospital |
| `experiments.py`, `experiments.*` | the SBP/DBP, hospital-label and A→B comparisons |
