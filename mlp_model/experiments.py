"""Two follow-up experiments on the chosen MLP, both with patient-clustered bootstrap CIs.

1. **Does the model need SBP and DBP?** `features="no_bp"` keeps MAP, HR and Resp (plus age and
   sex) and drops the other two blood pressures. MAP stays because it is the outcome and its own
   history is the strongest predictor; the question is what the *other* pressures add.

2. **How much is lost going from hospital A to hospital B?** `scheme="site"` trains and selects
   inside set A only and never shows the model a set B patient. The held-out set A test set is
   the control: the drop from it to set B is the cost of the shift, separated from the fact that
   training on one hospital means roughly half as many patients.

Hyperparameters are **not** re-searched here - they are the ones `train_mlp.py` selected on
validation, held fixed so that only the feature set and the cohort change. Given the bootstrap
standard error of ~0.008 AUPRC, differences below roughly 0.015 are not interpretable.

Run:  python experiments.py            (~20 min on one core)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent / "data_preprocessing" / "model"):
    if (_candidate / "physionet_data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

import physionet_data as P
from final_eval import best_f1_threshold, confusion_metrics, predict
from train_mlp import (Config, INK2, SERIES, SEED, auprc, auroc, build_table, slice_lookback,
                       train_one)

EPOCHS, PATIENCE, N_BOOT = 25, 4, 200
VARIANT = "masked"


def bootstrap_ci(y, p, pid, fn=auprc, n_boot: int = N_BOOT, seed: int = 0):
    """Resample patients, not rows: origins inside one patient are not independent."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(pid)
    rows_of = {u: np.flatnonzero(pid == u) for u in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows_of[u] for u in pick])
        vals.append(fn(y[idx], p[idx]))
    return float(np.std(vals, ddof=1)), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def tables(patients, splits, stats, features, lookback, parts, include_site=False):
    data = {}
    for part in parts:
        ds = P.PhysioNetSequences(patients, splits[part], stats, variant=VARIANT,
                                  features=features, include_site=include_site)
        X, y, site, pid = build_table(ds, lookback)
        X = slice_lookback(X, lookback, lookback, ds.n_channels, len(ds.static_names))
        data[part] = (torch.from_numpy(X), y, site, pid)
    return data


def run(cfg, lookback, features, scheme, patients, include_site=False):
    """One training run: fit on train, select the epoch on val, score every held-out cohort."""
    splits = (P.make_splits(patients, seed=SEED) if scheme == "pooled"
              else P.make_site_splits(patients, seed=SEED))
    parts = ["train", "val", "test"] + (["external"] if scheme == "site" else [])
    stats = P.fit_stats(patients, splits["train"])
    data = tables(patients, splits, stats, features, lookback, parts, include_site)
    fit = {k: (v[0], v[1], v[2]) for k, v in data.items()}       # train_one wants 3-tuples
    res = train_one(cfg, fit, EPOCHS, PATIENCE)
    model = res["model"]

    pv = predict(model, data["val"][0])
    threshold = best_f1_threshold(data["val"][1], pv)
    rows = []
    for part in parts[2:]:                                        # test, and external if present
        X, y, site, pid = data[part]
        p = predict(model, X)
        se, lo, hi = bootstrap_ci(y, p, pid)
        m = confusion_metrics(y, p, threshold)
        rows.append({"features": features, "site_label": include_site,
                     "scheme": scheme, "cohort": part,
                     "n_patients": int(len(np.unique(pid))), "n_origins": int(len(y)),
                     "prevalence": float(y.mean()), "auprc": auprc(y, p), "auprc_se": se,
                     "auprc_lo": lo, "auprc_hi": hi, "auroc": auroc(y, p),
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "accuracy": m["accuracy"], "threshold": threshold,
                     "n_features": int(data["train"][0].shape[1]),
                     "train_patients": int(len(splits["train"])),
                     "val_auprc": res["val_auprc"], "best_epoch": res["epoch"]})
    return rows


def main() -> None:
    t0 = time.time()
    fm = json.loads((_HERE / "final_model.json").read_text())
    cfg = Config(tuple(fm["hidden"]), fm["dropout"], fm["lr"], fm["weight_decay"])
    lookback = int(fm["lookback_hours"])
    print(f"held fixed from train_mlp.py's validation search: {VARIANT}, {cfg.label()}, "
          f"lookback {lookback} h\n")

    patients = P.load_patients()
    rows = []
    # pooled split: both feature sets, with and without the hospital label as an input
    # A-only split: the label is degenerate there (every training patient is set A), so it is
    # only run without it
    jobs = [(f, "pooled", site) for f in ("primary", "no_bp") for site in (False, True)]
    jobs += [(f, "site", False) for f in ("primary", "no_bp")]
    for features, scheme, include_site in jobs:
        t1 = time.time()
        got = run(cfg, lookback, features, scheme, patients, include_site)
        rows += got
        head = got[0]
        print(f"{features:8s} {scheme:7s} site_label={str(include_site):5s} "
              f"({head['n_features']:3d} features, {head['train_patients']:,} train patients):")
        for r in got:
            print(f"    {r['cohort']:9s} AUPRC {r['auprc']:.4f} "
                  f"[{r['auprc_lo']:.4f}, {r['auprc_hi']:.4f}]  AUROC {r['auroc']:.4f}  "
                  f"prevalence {r['prevalence']:.3f}  ({time.time() - t1:.0f}s)")

    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(_HERE / "experiments.csv", index=False)

    pool = table[table.scheme == "pooled"].set_index(["features", "site_label"])
    print("\n--- 1. four pooled models: SBP/DBP in or out, hospital label in or out ---")
    print(f"  {'features':9s} {'site label':11s} {'n_feat':>7s} {'AUPRC':>8s} {'AUROC':>8s}")
    for f in ("primary", "no_bp"):
        for site in (False, True):
            r = pool.loc[(f, site)]
            print(f"  {f:9s} {str(site):11s} {int(r['n_features']):>7d} {r['auprc']:>8.4f} "
                  f"{r['auroc']:>8.4f}")
    print(f"\n  dropping SBP/DBP (no label):  {pool.loc[('no_bp', False), 'auprc'] - pool.loc[('primary', False), 'auprc']:+.4f} AUPRC")
    print(f"  adding the hospital label:    "
          f"{pool.loc[('primary', True), 'auprc'] - pool.loc[('primary', False), 'auprc']:+.4f} AUPRC (with SBP/DBP), "
          f"{pool.loc[('no_bp', True), 'auprc'] - pool.loc[('no_bp', False), 'auprc']:+.4f} (without)")

    print("\n--- 2. hospital A -> hospital B (trained and selected on A only) ---")
    for f in ("primary", "no_bp"):
        sub = table[(table.features == f) & (table.scheme == "site")].set_index("cohort")
        drop = sub.loc["test", "auprc"] - sub.loc["external", "auprc"]
        lift_a = sub.loc["test", "auprc"] / sub.loc["test", "prevalence"]
        lift_b = sub.loc["external", "auprc"] / sub.loc["external", "prevalence"]
        print(f"  {f:8s} held-out A {sub.loc['test','auprc']:.4f} -> set B "
              f"{sub.loc['external','auprc']:.4f}  (drop {drop:+.4f}; "
              f"lift over base rate {lift_a:.2f}x -> {lift_b:.2f}x; "
              f"AUROC {sub.loc['test','auroc']:.4f} -> {sub.loc['external','auroc']:.4f})")

    draw(table)
    (_HERE / "experiments.json").write_text(json.dumps(rows, indent=2))
    print(f"\ntotal {(time.time() - t0) / 60:.1f} min")
    print(f"written: {_HERE / 'experiments.csv'}\n         {_HERE / 'experiments.json'}"
          f"\n         {_HERE / 'experiments.png'}")


def draw(table) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    ax = axes[0]
    pooled = table[(table.scheme == "pooled") & (~table.site_label)]
    for i, f in enumerate(("primary", "no_bp")):
        r = pooled[pooled.features == f].iloc[0]
        ax.bar(i, r["auprc"], width=0.55, color=SERIES[i],
               yerr=[[r["auprc"] - r["auprc_lo"]], [r["auprc_hi"] - r["auprc"]]],
               capsize=5, ecolor=INK2, error_kw={"lw": 1.4})
        ax.annotate(f"{r['auprc']:.3f}", (i, r["auprc_hi"]), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=11, color=INK2)
    ax.axhline(pooled.iloc[0]["prevalence"], color=INK2, lw=1.4, ls="--")
    ax.set_xticks([0, 1], [f"with SBP, DBP\n({pooled[pooled.features=='primary'].iloc[0]['n_features']} features)",
                           f"without SBP, DBP\n({pooled[pooled.features=='no_bp'].iloc[0]['n_features']} features)"],
                  fontsize=11)
    ax.set_ylabel("Test AUPRC (dashed: event rate)", fontsize=11)
    diff = (pooled[pooled.features == "primary"].iloc[0]["auprc"]
            - pooled[pooled.features == "no_bp"].iloc[0]["auprc"])
    ax.set_title(f"Dropping SBP and DBP costs {diff:+.3f} AUPRC", fontsize=11)
    ax.tick_params(labelsize=11); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.75)

    ax = axes[1]
    site = table[table.scheme == "site"]
    width = 0.35
    for i, f in enumerate(("primary", "no_bp")):
        sub = site[site.features == f].set_index("cohort")
        for j, cohort in enumerate(("test", "external")):
            r = sub.loc[cohort]
            ax.bar(j + (i - 0.5) * width, r["auprc"], width=width, color=SERIES[i],
                   yerr=[[r["auprc"] - r["auprc_lo"]], [r["auprc_hi"] - r["auprc"]]],
                   capsize=4, ecolor=INK2, error_kw={"lw": 1.2},
                   label=f if j == 0 else None)
    for j, cohort in enumerate(("test", "external")):
        ax.plot([j - 0.45, j + 0.45], [site[site.cohort == cohort].iloc[0]["prevalence"]] * 2,
                color=INK2, lw=1.4, ls="--")
    ax.set_xticks([0, 1], ["held-out set A\n(internal)", "set B\n(external)"], fontsize=11)
    ax.set_ylabel("AUPRC (dashed: that cohort's event rate)", fontsize=11)
    s = site[site.features == "primary"].set_index("cohort")
    ax.set_title(f"Trained on set A only: AUPRC {s.loc['test','auprc']:.3f} -> "
                 f"{s.loc['external','auprc']:.3f}, AUROC "
                 f"{s.loc['test','auroc']:.3f} -> {s.loc['external','auroc']:.3f}", fontsize=11)
    ax.legend(loc="upper right", fontsize=11, borderaxespad=0.4)
    ax.tick_params(labelsize=11); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.75)

    fig.tight_layout()
    fig.savefig(_HERE / "experiments.png")


if __name__ == "__main__":
    main()
