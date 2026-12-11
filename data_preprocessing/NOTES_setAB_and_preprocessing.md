# Preprocessing: variables, splits, hyperparameters

**Task**: at each hour in the ICU, predict whether mean arterial pressure (MAP) will fall below
65 mmHg at any point in the next 6 hours.

This file records three decisions. The longer EDA write-up that led to them — site fingerprints,
the domain classifier, the harmonization of value grids — is kept in
[`NOTES_detailed_EDA_findings.md`](NOTES_detailed_EDA_findings.md).

---

## 1. Which variables, and why

**Six variables**, plus MAP which is both the outcome and an input:

| | variable | % of patient-hours missing |
|---|---|---|
| **outcome, and an input** | MAP | 12.5 |
| vital values | HR | 9.9 |
| | Resp | 15.4 |
| demographics | Age | 0.0 |
| | sex | 0.0 |
| | ICULOS | 0.0 |

### Chosen for low missingness

![Missingness by variable](EDA/03_missingness_by_variable.png)

The selection rule was the bottom block of this chart. Everything kept is missing in **at most
15.4%** of patient-hours. The next candidates are a long way behind:

| left out | % missing | why |
|---|---|---|
| **O2Sat** | **13.1** | clears the cut, but excluded on physiology — see below |
| SBP | 14.6 | MAP already carries it — see below |
| **HospAdmTime** | **0.0** | complete, but a hospital marker — see below |
| DBP | 31.3 | MAP already carries it; also the worst site marker in the data |
| Unit1 / Unit2 (ICU type) | 39.4 | *recorded* for 53% of set A against 70% of set B, so its missingness is close to a hospital label |
| Temp | 66.2 | |
| Glucose and every other lab | 83–100 | |

Two variables clear the missingness cut and are still left out. Both exclusions are argued
below, because "it was missing too often" is not the reason for either.

MAP is an input as well as the target because its own recent history is the strongest predictor
available — the within-patient correlation at a one-hour lag is 0.41.

### Why SBP and DBP are not used

**MAP already carries their information.** The three pressures are linked by
MAP ≈ DBP + (SBP − DBP)/3 and are strongly collinear, and the model is given 12 hours of MAP's
own history regardless.

**We tested it rather than assuming it.** The same MLP, same split, same hyperparameters, with
and without the two pressures:

| feature set | inputs | validation AUPRC | test AUPRC | test AUROC |
|---|---|---|---|---|
| with SBP, DBP | 195 | 0.5854 | 0.5887 | 0.8298 |
| **without SBP, DBP** | **123** | 0.5817 | 0.5854 | 0.8285 |

A difference of 0.0037 on validation and 0.0033 on test — nothing. The same held when the model
was trained on hospital A alone and tested on hospital B (0.6322 / 0.4740 with them,
0.6267 / 0.4789 without). So they were dropped: 72 fewer inputs, no loss.

Dropping DBP also removed the worst variable in the dataset for hospital leakage — it is missing
for 48.1% of set A patients against 13.9% of set B, by far the strongest site marker we found.
**The final feature set contains no variable whose missingness pattern tracks the hospital.**

### Why O2Sat is not used

It passes the missingness rule (13.1%, less than Resp) and it is not collinear with MAP the way
the other pressures are, so it was tried. **In an ICU, SpO2 is actively regulated.** Oxygen
therapy holds it in a narrow band and it is capped at 100%, so most of what it would otherwise
tell you has already been absorbed by the treatment:

| | median | within-patient SD | coefficient of variation |
|---|---|---|---|
| **O2Sat** | 98.0 | **1.71** | **3.0%** |
| MAP | 80.0 | 9.15 | 19.8% |
| HR | 83.5 | 7.53 | 20.5% |
| Resp | 18.0 | 3.18 | 27.2% |

97.0% of all readings fall between 92 and 100, and **24.2% sit exactly at the 100% ceiling**. Its
relative variation is six to nine times smaller than the other vitals'. Adding it to the model
matched that: validation AUPRC 0.5795 against 0.5817 without it, test 0.5845 against 0.5854 — 36
more inputs, nothing gained.

### Why HospAdmTime is not used

Hours between hospital admission and ICU admission; negative means the patient was on a ward
first. It is complete (0% missing) and clinically sensible — a long wait before the ICU says
something about the pathway — but it is close to a hospital label.

![HospAdmTime, set A against set B](EDA/09j_hospadmtime.png)

**Set B never records a positive value and its maximum is exactly 0.00**, while 1.3% of set A is
positive, up to +24 h. **45.4% of set A reaches the ICU within an hour of admission against 15.0%
of set B.** On its own the variable identifies the hospital at **AUROC 0.77** from a gradient-boosted tree
ensemble (`HistGradientBoostingClassifier`, depth 3, 5-fold out-of-fold) — more than every other
feature combined (0.71). **Logistic regression on the same variable gets only 0.59**, and the gap
between the two is the point. A linear model has one coefficient for the variable, so it can only
express "lower values mean set B". A tree splits at thresholds, so it can isolate *exactly zero*
and *greater than zero*. The signal lives in those hard edges, which is a recording convention,
not a patient property.

**Its SMD would have waved it through.** This is the one place in the project where the two
measures disagree sharply, so both are worth keeping:

| variable | SMD | site AUROC |
|---|---|---|
| MAP | −0.667 | 0.683 |
| Age | +0.169 | 0.557 |
| HR | +0.116 | 0.549 |
| sex | +0.084 | 0.519 |
| **HospAdmTime** | **+0.073** — under the 0.1 line | **0.714** — the highest of any variable |
| ICULOS | +0.067 | 0.539 |
| Resp | −0.021 | 0.615 |

SMD compares means scaled by a pooled SD. HospAdmTime's means are −45.0 h and −52.8 h, both
dragged by a tail reaching −5,367 h, so the standardized gap comes out at 0.073 — negligible by
our own rule. The single-feature AUROC asks a different question: can *any* model tell the sites
apart from this variable alone — the AUROC column uses a boosted tree precisely because it can
pick up shapes a linear model cannot. **A difference in shape is invisible to the first and
obvious to the second.** Resp is a milder case of the same thing (SMD −0.021, AUROC 0.615: set
B's respiratory rates sit on a few integers where set A's are spread out).

Including it would put a hospital indicator into the model through the back door, which is the
one thing section 2's split design is trying to avoid.

### How the two hospitals compare on exactly these variables

![Set A vs set B on the modelled variables](EDA/09c_setAB_violins.png)

One row per patient; each vital is that patient's median over the first 24 hours. Titles carry
the standardized mean difference (SMD) and its 95% CI — SMD is used rather than a p-value because
with ~20,000 patients per set every difference is "significant", and `|SMD| > 0.1` is the usual
line for one that matters.

| variable | set A | set B | SMD |
|---|---|---|---|
| **MAP** (outcome) | 77.7 | 86.1 | **−0.66** |
| HR | 84.2 | 82.4 | +0.12 |
| Age | 62.6 | 59.9 | +0.12 |
| sex (male) | 58.2% | 53.7% | +0.09 |
| ICULOS | 40 h | 38 h | +0.07 |
| Resp | 18.1 | 18.2 | −0.03 |

**The hospitals differ mainly in the outcome itself.** Set A runs 8 mmHg lower on MAP and its
patients cross the thresholds about twice as often (MAP < 65 in 29.5% of 6-hour windows against
14.7%; MAP < 60 in 16.2% against 6.5%). Everything else is near or below the 0.1 line.

Two cautions when reading the figure. Sex is binary, so it is drawn as a proportion with its 95%
CI rather than a violin. And the shape of the ICULOS panel comes from how the challenge truncated
its records — patient counts jump fourfold at 36 hours and fall off a cliff at 60 — not from
clinical length of stay, so its SMD describes the record format more than the patients.

---

## 2. How the data is split

Two schemes, both selected with `make_loaders(scheme=...)`. Both are **70 / 15 / 15, by patient,
seed 123**, and both stratify.

| `scheme` | train / val / test | extra loader | stratified on |
|---|---|---|---|
| `"pooled"` (default) | both hospitals mixed | — | site × ever-hypotensive |
| `"site"` | set A only | `external` = all set B | ever-hypotensive |

**By patient, never by row.** Every hour of a patient lands in one split; otherwise adjacent
hours of the same patient would appear in both training and test.

**Stratified on site × ever-hypotensive**, where "ever-hypotensive" means the patient's MAP drops
below 65 at least once during the stay. Those are the two things the split cannot be allowed to
get wrong: the hospital mix, because the two sites differ, and the label, because an uneven event
rate would make the test score incomparable with validation. Inside set A the site term is
constant, so the rule reduces to ever-hypotensive.

| | patients | % set B | % ever below 65 | largest \|SMD\| vs the other splits |
|---|---|---|---|---|
| **pooled** train | 27,945 | 49.1% | 54.5% | 0.021 |
| val | 5,987 | 49.1% | 54.5% | 0.019 |
| test | 5,990 | 49.1% | 54.5% | 0.031 |
| **site** train | 14,235 | 0% | 68.6% | 0.021 |
| val | 3,050 | 0% | 68.6% | 0.028 |
| test | 3,051 | 0% | 68.6% | 0.037 |
| external (set B) | 19,586 | 100% | 39.8% | held out by design |

No feature exceeds \|SMD\| 0.1 in either scheme, so neither split introduced an imbalance of its
own. `model/batch_effect.py` re-checks this and writes `batch_effect_splits.csv` and
`batch_effect_site_splits.csv`.

**A forecast origin counts only if** MAP is measured at that hour, the patient is not already
below 65 (the task is early warning, not detection), and all six future hours were measured.
That gives 533,158 training origins with a 22.3% event rate.

---

## 3. Hyperparameters

**Everything below was chosen on the validation split. Test was scored once, at the end.**

| hyperparameter | value | chosen how |
|---|---|---|
| missing-data handling | **`masked`** — nothing imputed; a mask channel and an hours-since-last channel instead | best validation AUPRC of three (`masked`, `ffill`, `median`) |
| hidden layers | **256 × 128**, ReLU | 8 configurations sampled from a 48-point grid, seed 123 |
| dropout | **0.3** | same search |
| optimiser | **AdamW**, lr **3e-4**, weight decay **1e-3** | same search |
| lookback window | **12 h** (hours t−11 … t) | second stage: 2 / 4 / 6 / 8 / 10 / 12 h, re-run on the final feature set |
| input width | **123** = 12 h × 10 channels + age, sex, history | follows from the above |
| loss | binary cross-entropy (`BCEWithLogitsLoss`) | fixed |
| batch size | 1024 | fixed |
| early stopping | validation AUPRC, patience 4 | fixed; the chosen model ran 20 epochs |
| decision threshold | **0.315** | maximises F1 on validation; must be re-derived whenever the model changes |

The threshold is not a model parameter. AUPRC and AUROC need no cut-point, but precision, recall,
F1 and accuracy do — 0.315 is where the predicted probability has to sit before an alarm is
raised, and lowering it trades precision for recall without retraining anything.

**Final model on the test set** (`../mlp_model/final_model.json`, weights in `final_model.pt`):
123 inputs, threshold 0.315.

| | precision | recall | F1 | accuracy | AUPRC | AUROC |
|---|---|---|---|---|---|---|
| pooled | 0.505 | 0.674 | 0.577 | 0.780 | 0.585 | 0.829 |
| set A | 0.538 | 0.725 | 0.618 | 0.734 | 0.628 | 0.807 |
| set B | 0.426 | 0.557 | 0.483 | 0.830 | 0.477 | 0.828 |

The event rate is 0.223, so the pooled AUPRC is a 2.6× lift. **Precision, F1 and AUPRC cannot be
compared between the two hospitals** — their event rates differ twofold, precision is bounded by
the base rate and AUPRC's floor *is* the base rate. AUROC is the prevalence-free one, and on it
set B scores slightly higher (0.828 against 0.807). Accuracy is the weakest of the four: 77.7% of
origins are negative, so "never raise an alarm" already scores 0.777.
