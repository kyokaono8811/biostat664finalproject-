"""Final model: the masked variant, with the threshold-based metrics the report needs.

Everything here is decided on validation and measured once on test:

    architecture + optimiser   chosen in stage 1 of train_mlp.py   (validation AUPRC)
    lookback window            chosen in stage 2 of train_mlp.py   (validation AUPRC)
    decision threshold         chosen here, by maximising F1 on validation

Precision, recall, F1 and accuracy are all threshold-dependent, unlike the AUPRC/AUROC reported
so far, so the threshold has to come from somewhere; taking it from validation keeps test clean.

Accuracy is reported because it is asked for, but it is the weakest of the four here: 77.7% of
test origins are negative, so "never raise an alarm" already scores 0.777 pooled, 0.703 on set A
and 0.858 on set B. Those no-skill values are printed and drawn alongside the model.

Run:  python final_eval.py            (uses model/mlp_best.json + model/mlp_lookback.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path

# physionet_data.py sits next to this file in the working tree, and one folder over in the
# repository layout (mlp_model/ beside data_preprocessing/model/). Find it either way, so the
# script runs unchanged from both.
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent / "data_preprocessing" / "model"):
    if (_candidate / "physionet_data.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise ModuleNotFoundError(
        "physionet_data.py not found next to this file or in ../data_preprocessing/model")

from physionet_data import PhysioNetSequences, fit_stats, load_patients, make_splits
from train_mlp import (Config, INK2, SERIES, SEED, auprc, auroc, build_table, slice_lookback,
                       train_one)

HERE = Path(__file__).resolve().parent
VARIANT = "masked"          # ffill and median were indistinguishable; masked won on validation
# Two settled decisions, not search results (NOTES section 4): SBP and DBP add nothing once MAP's
# own history is in the window, and the hospital indicator is left out so the model is not tied
# to these two hospitals. Everything else below is whatever the validation search picked.
FEATURES = "no_bp"
INCLUDE_SITE = False
EPOCHS, PATIENCE = 25, 4


def confusion_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Precision, recall, F1 and accuracy at one decision threshold."""
    pred = (p >= threshold).astype(np.float32)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "alarm_rate": float(pred.mean()), "prevalence": float(y.mean())}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The threshold that maximises F1, searched on a fine grid of the predicted probabilities."""
    grid = np.quantile(p, np.linspace(0.01, 0.99, 197))
    scores = [confusion_metrics(y, p, t)["f1"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def predict(model, X: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(torch.cat([model(X[i:i + 8192]).squeeze(1)
                                        for i in range(0, len(X), 8192)])).numpy()


def main() -> None:
    best = json.loads((HERE / "mlp_best.json").read_text())[VARIANT]
    chosen = json.loads((HERE / "mlp_lookback.json").read_text())[VARIANT]
    cfg = Config(tuple(best["hidden"]), best["dropout"], best["lr"], best["weight_decay"])
    lookback = int(chosen["lookback"])
    print(f"final model: {VARIANT}, {cfg.label()}, lookback {lookback} h "
          f"(all three picked on validation AUPRC)")

    patients = load_patients()
    splits = make_splits(patients, seed=SEED)
    stats = fit_stats(patients, splits["train"])
    data = {}
    for part in ("train", "val", "test"):
        ds = PhysioNetSequences(patients, splits[part], stats, variant=VARIANT, features=FEATURES,
                                include_site=INCLUDE_SITE)
        X, y, site, _ = build_table(ds, lookback)
        X = slice_lookback(X, lookback, lookback, ds.n_channels, len(ds.static_names))
        data[part] = (torch.from_numpy(X), y, site)
    print(f"{data['train'][0].shape[1]} input features | "
          f"{len(data['train'][1]):,} train / {len(data['val'][1]):,} val / "
          f"{len(data['test'][1]):,} test origins")

    res = train_one(cfg, data, EPOCHS, PATIENCE)
    model = res["model"]
    pv, yv, sv = predict(model, data["val"][0]), data["val"][1], data["val"][2]
    pt, yt, st = predict(model, data["test"][0]), data["test"][1], data["test"][2]

    threshold = best_f1_threshold(yv, pv)
    print(f"\nthreshold chosen on validation (max F1): {threshold:.4f}")
    print(f"validation AUPRC {auprc(yv, pv):.4f} | test AUPRC {auprc(yt, pt):.4f} | "
          f"test AUROC {auroc(yt, pt):.4f}")

    out = {"variant": VARIANT, "features": FEATURES, "include_site": INCLUDE_SITE,
           "vitals": ds.vital_names, "static": ds.static_names, "lookback_hours": lookback,
           "hidden": list(cfg.hidden), "dropout": cfg.dropout, "lr": cfg.lr,
           "weight_decay": cfg.weight_decay, "batch_size": 1024, "optimizer": "AdamW",
           "loss": "BCEWithLogits", "epochs_run": res["epoch"] + 1, "seed": SEED,
           "n_input_features": int(data["train"][0].shape[1]),
           "threshold": threshold, "threshold_rule": "max F1 on validation",
           "val_auprc": auprc(yv, pv), "test_auprc": auprc(yt, pt), "test_auroc": auroc(yt, pt),
           "test": {}}
    print(f"\n{'group':8s} {'n':>8s} {'prev':>6s} {'precision':>10s} {'recall':>8s} "
          f"{'F1':>7s} {'accuracy':>9s} {'no-skill acc':>13s} {'alarms':>7s}")
    for label, sel in (("pooled", np.ones(len(yt), bool)), ("set A", st == 0), ("set B", st == 1)):
        m = confusion_metrics(yt[sel], pt[sel], threshold)
        m["no_skill_accuracy"] = 1 - m["prevalence"]
        m["auprc"] = auprc(yt[sel], pt[sel])
        m["auroc"] = auroc(yt[sel], pt[sel])
        out["test"][label] = m
        print(f"{label:8s} {int(sel.sum()):>8,} {m['prevalence']:>6.3f} {m['precision']:>10.3f} "
              f"{m['recall']:>8.3f} {m['f1']:>7.3f} {m['accuracy']:>9.3f} "
              f"{m['no_skill_accuracy']:>13.3f} {m['alarm_rate']:>7.3f}")

    # A single pooled threshold is not obviously right when the two sites differ twofold in base
    # rate. Choose one inside each hospital's validation rows and see what moves.
    print(f"\nper-site thresholds, each chosen on that hospital's validation rows:")
    print(f"{'group':8s} {'threshold':>10s} {'precision':>10s} {'recall':>8s} {'F1':>7s} "
          f"{'accuracy':>9s} {'alarms':>7s}")
    out["per_site_threshold"] = {}
    for label, s_id in (("set A", 0), ("set B", 1)):
        thr = best_f1_threshold(yv[sv == s_id], pv[sv == s_id])
        m = confusion_metrics(yt[st == s_id], pt[st == s_id], thr)
        out["per_site_threshold"][label] = m
        print(f"{label:8s} {thr:>10.4f} {m['precision']:>10.3f} {m['recall']:>8.3f} "
              f"{m['f1']:>7.3f} {m['accuracy']:>9.3f} {m['alarm_rate']:>7.3f}")

    (HERE / "final_model.json").write_text(json.dumps(out, indent=2))
    torch.save({"state_dict": model.state_dict(), "config": out},
               HERE / "final_model.pt")
    draw(out)
    print(f"\nwritten: {HERE / 'final_model.json'}\n         {HERE / 'final_model.pt'}"
          f"\n         {HERE / 'final_metrics.png'}")


def draw(out: dict) -> None:
    """Four-axis radar: precision, F1, accuracy, recall, one trace per hospital."""
    keys = ["precision", "f1", "accuracy", "recall"]
    labels = ["Precision", "F₁ score", "Accuracy", "Recall"]
    # precision top, F1 right, accuracy bottom, recall left - the order of the reference figure
    angles = np.array([np.pi / 2, 0.0, 3 * np.pi / 2, np.pi])
    closed = np.concatenate([angles, angles[:1]])

    fig, ax = plt.subplots(figsize=(6.4, 6.4), subplot_kw={"projection": "polar"})
    for i, group in enumerate(("set A", "set B")):
        vals = [out["test"][group][k] for k in keys]
        ax.plot(closed, vals + vals[:1], "o-", color=SERIES[i], lw=2, ms=6,
                label=f"{group} (n = {int(out['test'][group]['tp'] + out['test'][group]['fp'] + out['test'][group]['fn'] + out['test'][group]['tn']):,})")
        ax.fill(closed, vals + vals[:1], color=SERIES[i], alpha=0.12)
    ax.set_thetagrids(np.degrees(angles), labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1.0"], fontsize=11)
    ax.tick_params(labelsize=11)
    ax.grid(color="#e1e0d9", linewidth=0.8)
    p = out["test"]["pooled"]
    ax.set_title(f"Test at the validation threshold {out['threshold']:.2f}: "
                 f"F₁ {p['f1']:.2f}, recall {p['recall']:.2f}", fontsize=11, pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=11,
              borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(HERE / "final_metrics.png")


if __name__ == "__main__":
    main()
