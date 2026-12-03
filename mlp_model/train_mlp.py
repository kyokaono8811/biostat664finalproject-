"""MLP baseline for "will MAP fall below 65 mmHg in the next 6 hours?".

An MLP has no notion of time, so the sequences have to be flattened first. Every legitimate
forecast origin (see `physionet_data`: MAP measured now, patient not already below 65, all six
future hours measured) becomes one training row:

    [ the last LOOKBACK hours of every channel, flattened ] + [ static features ] + [ history len ]

Rows are left-padded with zeros when a patient has fewer than LOOKBACK hours of record; since the
channels are standardised, zero is the training mean, and the extra `history` feature tells the
model how much of the window was real.

The same grid is searched for each of the three missing-data strategies, so the comparison between
them is not confounded by one of them getting a luckier hyperparameter:

    masked   nothing imputed: value 0 + mask channel + hours-since-last channel
    ffill    last observation carried forward, leading gap = training median
    median   every gap gets the training median of that variable

Selection is on **validation AUPRC** (prevalence is ~22%, so AUPRC's floor is 0.22 and AUROC
flatters a model on this kind of imbalance). The winner per strategy is then scored once on test,
reported per hospital, because the two sites have very different base rates (29.7% vs 14.2%).

Run:

    python train_mlp.py                 # full search, writes mlp_results.csv / .json / .png
    python train_mlp.py --budget 4 --epochs 8 --smoke    # quick check on a subset
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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

from physionet_data import (FEATURE_SETS, PhysioNetSequences, VARIANTS, fit_stats, load_patients,
                            make_splits)

HERE = Path(__file__).resolve().parent
SEED = 123
LOOKBACK = 8            # hours of history handed to the MLP at each origin
BATCH_SIZE = 1024
INK2, AXIS, SURFACE = "#52514e", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "xtick.color": AXIS, "ytick.color": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 11,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})

# The search space. Small and explicit: with one CPU core a random search over a few hundred
# configurations is not affordable, and these ranges bracket what works for a tabular MLP.
GRID = {
    "hidden": [(128, 64), (256, 128), (512, 256), (256, 128, 64)],
    "dropout": [0.1, 0.3],
    "lr": [3e-3, 1e-3, 3e-4],
    "weight_decay": [1e-5, 1e-3],
}


@dataclass
class Config:
    hidden: tuple
    dropout: float
    lr: float
    weight_decay: float

    def label(self) -> str:
        return (f"{'x'.join(str(h) for h in self.hidden)} do{self.dropout} "
                f"lr{self.lr:g} wd{self.weight_decay:g}")


def sample_configs(budget: int, seed: int = SEED) -> list[Config]:
    """Random search over the grid, without replacement, identical for every variant."""
    rng = np.random.default_rng(seed)
    all_combos = [Config(h, d, lr, wd) for h in GRID["hidden"] for d in GRID["dropout"]
                  for lr in GRID["lr"] for wd in GRID["weight_decay"]]
    idx = rng.permutation(len(all_combos))[:budget]
    return [all_combos[i] for i in sorted(idx)]


# ------------------------------------------------------------------ flatten sequences to a table

def build_table(ds: PhysioNetSequences, lookback: int = LOOKBACK):
    """One row per forecast origin: the last `lookback` hours flattened, plus the static block.

    Column layout, which `slice_lookback` relies on:
        [ hour L-1 (oldest) ... hour 0 (newest) ] x channels | static | hours of history available
    The history column is stored unnormalised so a shorter window can be cut out of a longer one.
    """
    xs, ys, sites, pats = [], [], [], []
    for i in range(len(ds)):
        item = ds[i]
        keep = item["origin"].numpy() > 0
        if not keep.any():
            continue
        x = item["x"].numpy()                                   # (T, C)
        pad = np.zeros((lookback - 1, x.shape[1]), dtype=np.float32)
        padded = np.concatenate([pad, x], axis=0)               # (T + L - 1, C)
        win = np.lib.stride_tricks.sliding_window_view(padded, lookback, axis=0)   # (T, C, L)
        win = win.transpose(0, 2, 1).reshape(len(x), -1)        # (T, L * C), oldest hour first
        history = np.minimum(np.arange(1, len(x) + 1), lookback)[:, None].astype(np.float32)
        static = np.repeat(item["static"].numpy()[None, :], len(x), axis=0)
        xs.append(np.concatenate([win[keep], static[keep], history[keep]], axis=1).astype(np.float32))
        ys.append(item["event"].numpy()[keep].astype(np.float32))
        sites.append(np.full(int(keep.sum()), int(item["site"]), dtype=np.int64))
        pats.append(np.full(int(keep.sum()), ds.indices[i], dtype=np.int64))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(sites), np.concatenate(pats))


def table_for(ds: PhysioNetSequences, lookback: int):
    """build_table + the normalisation that `slice_lookback` would otherwise apply."""
    X, y, site, pat = build_table(ds, lookback)
    n_ch = ds.n_channels
    return slice_lookback(X, lookback, lookback, n_ch, len(ds.static_names)), y, site, pat


def slice_lookback(X: np.ndarray, k: int, built_with: int, n_channels: int, n_static: int):
    """Cut a `k`-hour window out of a table built with a longer one - the newest k hour-blocks,
    the static block, and the history column renormalised to the shorter window."""
    if k > built_with:
        raise ValueError(f"cannot widen a window: asked {k}, table built with {built_with}")
    win_end = built_with * n_channels
    win = X[:, (built_with - k) * n_channels:win_end]
    static = X[:, win_end:win_end + n_static]
    history = np.minimum(X[:, -1:], k) / k
    return np.concatenate([win, static, history], axis=1).astype(np.float32)


# --------------------------------------------------------------------------------------- metrics

def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUROC with ties handled by average ranks."""
    n1, n0 = float(y.sum()), float((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    sp = p[order]                                     # average the ranks inside each tie group
    start = 0
    for i in range(1, len(sp) + 1):
        if i == len(sp) or sp[i] != sp[start]:
            ranks[order[start:i]] = (start + 1 + i) / 2
            start = i
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision: the step-wise area under the precision-recall curve."""
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def evaluate(model: nn.Module, X: torch.Tensor, y: np.ndarray, site: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(torch.cat([model(X[i:i + 8192]).squeeze(1)
                                     for i in range(0, len(X), 8192)])).numpy()
    out = {"auprc": auprc(y, p), "auroc": auroc(y, p), "prevalence": float(y.mean())}
    for s, name in ((0, "A"), (1, "B")):
        sel = site == s
        if sel.any():
            out[f"auprc_{name}"] = auprc(y[sel], p[sel])
            out[f"auroc_{name}"] = auroc(y[sel], p[sel])
            out[f"prevalence_{name}"] = float(y[sel].mean())
    return out


# -------------------------------------------------------------------------------------- training

def make_mlp(n_in: int, cfg: Config) -> nn.Module:
    layers, prev = [], n_in
    for h in cfg.hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_one(cfg: Config, data: dict, epochs: int, patience: int, seed: int = SEED) -> dict:
    """Train one configuration, early-stopping on validation AUPRC; returns the best state."""
    torch.manual_seed(seed)
    Xtr, ytr = data["train"][0], data["train"][1]
    model = make_mlp(Xtr.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    ytr_t = torch.from_numpy(ytr).unsqueeze(1)
    gen = torch.Generator().manual_seed(seed)

    best = {"val_auprc": -1.0, "epoch": -1, "state": None}
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(idx)
        val = evaluate(model, data["val"][0], data["val"][1], data["val"][2])
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), **val})
        if val["auprc"] > best["val_auprc"]:
            best = {"val_auprc": val["auprc"], "val_auroc": val["auroc"], "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    return {"model": model, "history": history, **{k: v for k, v in best.items() if k != "state"}}


def lookback_study(args, patients, splits, stats, lookbacks) -> None:
    """How far back should the window reach? Stage two of a staged search: take the winning
    configuration for each strategy and vary only the lookback, selecting on validation AUPRC.

    The table is built once at the longest window and sliced down, so the 15 runs cost three
    builds rather than fifteen. Staged rather than joint: a joint search over lookback and the
    other four hyperparameters is 3x the budget, and the EDA's lag correlations
    (0.41 at 1 h, 0.09 at 6 h, 0.04 at 8 h) say the window length is not strongly coupled to
    network width.
    """
    import pandas as pd
    best_prev = json.loads((HERE / "mlp_best.json").read_text())
    longest = max(lookbacks)
    rows, chosen = [], {}
    for variant in VARIANTS:
        b = best_prev[variant]
        cfg = Config(tuple(b["hidden"]), b["dropout"], b["lr"], b["weight_decay"])
        raw = {}
        for part in ("train", "val", "test"):
            ds = PhysioNetSequences(patients, splits[part], stats, variant=variant,
                                    features=args.features)
            X, y, site, _ = build_table(ds, longest)
            raw[part] = (X, y, site, ds.n_channels, len(ds.static_names))
        print(f"\n=== {variant} === config {cfg.label()} | tables built at {longest} h")
        for k in lookbacks:
            data = {part: (torch.from_numpy(slice_lookback(X, k, longest, n_ch, n_st)), y, site)
                    for part, (X, y, site, n_ch, n_st) in raw.items()}
            t1 = time.time()
            res = train_one(cfg, data, args.epochs, args.patience)
            test = evaluate(res["model"], *data["test"])
            rows.append({"variant": variant, "lookback": k,
                         "n_features": data["train"][0].shape[1],
                         "val_auprc": res["val_auprc"], "val_auroc": res["val_auroc"],
                         "test_auprc": test["auprc"], "test_auprc_A": test["auprc_A"],
                         "test_auprc_B": test["auprc_B"], "test_auroc": test["auroc"],
                         "best_epoch": res["epoch"], "seconds": time.time() - t1})
            print(f"  lookback {k:2d} h ({data['train'][0].shape[1]:3d} features): "
                  f"val AUPRC {res['val_auprc']:.4f}  test AUPRC {test['auprc']:.4f}  "
                  f"({time.time() - t1:.0f}s)")
        sub = [r for r in rows if r["variant"] == variant]
        chosen[variant] = max(sub, key=lambda r: r["val_auprc"])
        print(f"  -> validation picks lookback {chosen[variant]['lookback']} h")

    table = pd.DataFrame(rows)
    table.to_csv(HERE / "mlp_lookback.csv", index=False)
    print("\nvalidation AUPRC by lookback:")
    print(table.pivot(index="lookback", columns="variant", values="val_auprc").round(4).to_string())

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, variant in enumerate(VARIANTS):
        sub = table[table["variant"] == variant].sort_values("lookback")
        ax.plot(sub["lookback"], sub["val_auprc"], "o-", color=SERIES[i], ms=7, label=variant)
        ax.scatter([chosen[variant]["lookback"]], [chosen[variant]["val_auprc"]], s=170,
                   facecolor="none", edgecolor=SERIES[i], linewidth=2, zorder=5)
    ax.set_xticks(lookbacks, [str(k) for k in lookbacks], fontsize=11)
    ax.set_xlabel("Lookback window handed to the MLP (hours of history)", fontsize=11)
    ax.set_ylabel("Validation AUPRC", fontsize=11)
    picks = ", ".join(f"{v} {chosen[v]['lookback']} h" for v in VARIANTS)
    ax.set_title(f"Validation picks: {picks}", fontsize=11)
    ax.legend(loc="lower right", fontsize=11, borderaxespad=0.4)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "mlp_lookback.png")
    (HERE / "mlp_lookback.json").write_text(json.dumps(chosen, indent=2, default=str))
    print(f"written: {HERE / 'mlp_lookback.csv'}\n         {HERE / 'mlp_lookback.png'}"
          f"\n         {HERE / 'mlp_lookback.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=8, help="configurations per imputation strategy")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lookback", type=int, default=LOOKBACK)
    ap.add_argument("--features", default="primary", choices=list(FEATURE_SETS))
    ap.add_argument("--smoke", action="store_true", help="use 1/10 of the patients, for a dry run")
    ap.add_argument("--study-lookback", default="", metavar="2,4,6,8,12",
                    help="stage two: reuse each strategy's winning config and vary the window")
    args = ap.parse_args()

    t0 = time.time()
    patients = load_patients()
    splits = make_splits(patients, seed=SEED)
    if args.smoke:
        splits = {k: v[::10] for k, v in splits.items()}
    stats = fit_stats(patients, splits["train"])
    if args.study_lookback:
        lookbacks = [int(v) for v in args.study_lookback.split(",")]
        print(f"{len(patients):,} patients | lookback study {lookbacks} | "
              f"features '{args.features}'")
        lookback_study(args, patients, splits, stats, lookbacks)
        print(f"\ntotal {(time.time() - t0) / 60:.1f} min")
        return

    configs = sample_configs(args.budget)
    print(f"{len(patients):,} patients | lookback {args.lookback} h | features '{args.features}' "
          f"| {len(configs)} configs x {len(VARIANTS)} strategies")

    rows, best_per_variant = [], {}
    for variant in VARIANTS:
        data = {}
        for part in ("train", "val", "test"):
            ds = PhysioNetSequences(patients, splits[part], stats, variant=variant,
                                    features=args.features)
            X, y, site, _ = table_for(ds, args.lookback)
            data[part] = (torch.from_numpy(X), y, site)
        n_in = data["train"][0].shape[1]
        print(f"\n=== {variant} === {n_in} input features | "
              f"{len(data['train'][1]):,} train / {len(data['val'][1]):,} val / "
              f"{len(data['test'][1]):,} test origins | "
              f"event rate {data['train'][1].mean():.3f}")

        for cfg in configs:
            t1 = time.time()
            res = train_one(cfg, data, args.epochs, args.patience)
            rows.append({"variant": variant, **asdict(cfg), "config": cfg.label(),
                         "val_auprc": res["val_auprc"], "val_auroc": res["val_auroc"],
                         "best_epoch": res["epoch"], "seconds": time.time() - t1})
            print(f"  {cfg.label():34s} val AUPRC {res['val_auprc']:.4f}  "
                  f"AUROC {res['val_auroc']:.4f}  (epoch {res['epoch']}, {time.time() - t1:.0f}s)")
            if variant not in best_per_variant or res["val_auprc"] > best_per_variant[variant]["val_auprc"]:
                best_per_variant[variant] = {"cfg": cfg, "res": res, "val_auprc": res["val_auprc"]}

        b = best_per_variant[variant]
        test = evaluate(b["res"]["model"], *data["test"])
        b["test"] = test
        b["n_features"] = n_in
        print(f"  -> best: {b['cfg'].label()}")
        print(f"     test AUPRC {test['auprc']:.4f} (set A {test['auprc_A']:.4f} / "
              f"set B {test['auprc_B']:.4f}), AUROC {test['auroc']:.4f}")

    import pandas as pd
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "mlp_results.csv", index=False)
    summary = {v: {"config": b["cfg"].label(), **asdict(b["cfg"]),
                   "n_features": b["n_features"], "val_auprc": b["val_auprc"],
                   "test": b["test"]} for v, b in best_per_variant.items()}
    summary["_meta"] = {"lookback": args.lookback, "features": args.features, "seed": SEED,
                        "budget": args.budget, "epochs": args.epochs, "smoke": args.smoke,
                        "minutes": (time.time() - t0) / 60}
    (HERE / "mlp_best.json").write_text(json.dumps(summary, indent=2, default=str))

    draw(results, best_per_variant)
    print(f"\ntotal {(time.time() - t0) / 60:.1f} min")
    print(f"written: {HERE / 'mlp_results.csv'}\n         {HERE / 'mlp_best.json'}"
          f"\n         {HERE / 'mlp_results.png'}")


def draw(results, best_per_variant) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for i, variant in enumerate(VARIANTS):
        sub = results[results["variant"] == variant].sort_values("val_auprc")
        ax.scatter(sub["val_auprc"], np.full(len(sub), i) + np.linspace(-0.12, 0.12, len(sub)),
                   s=48, color=SERIES[i], alpha=0.85)
        ax.scatter([sub["val_auprc"].max()], [i], s=150, facecolor="none", edgecolor=SERIES[i],
                   linewidth=2)
    ax.set_yticks(range(len(VARIANTS)), [f"{v}\n({len(results[results['variant'] == v])} configs)"
                                         for v in VARIANTS], fontsize=11)
    ax.set_xlabel("Validation AUPRC (circled: best configuration kept)", fontsize=11)
    spread = results.groupby("variant")["val_auprc"].agg(["min", "max"])
    ax.set_title(f"Hyperparameter spread within a strategy: "
                 f"{(spread['max'] - spread['min']).max():.3f} AUPRC", fontsize=11)
    ax.tick_params(labelsize=11)

    ax = axes[1]
    width = 0.26
    for i, variant in enumerate(VARIANTS):
        t = best_per_variant[variant]["test"]
        for j, key in enumerate(("auprc", "auprc_A", "auprc_B")):
            ax.bar(j + (i - 1) * width, t[key], width=width, color=SERIES[i],
                   label=variant if j == 0 else None)
            ax.annotate(f"{t[key]:.3f}", (j + (i - 1) * width, t[key]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=11, color=INK2)
    floor = best_per_variant[VARIANTS[0]]["test"]
    for j, key in enumerate(("prevalence", "prevalence_A", "prevalence_B")):
        ax.plot([j - 0.45, j + 0.45], [floor[key]] * 2, color=INK2, lw=1.4, ls="--", zorder=5)
    ax.set_xticks(range(3), ["pooled", "set A", "set B"], fontsize=11)
    ax.set_ylabel("Test AUPRC (dashed: event rate, the floor)", fontsize=11)
    ax.set_title("Test AUPRC by imputation strategy and hospital", fontsize=11)
    ax.legend(loc="upper right", fontsize=11, borderaxespad=0.4)
    ax.tick_params(labelsize=11)
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(HERE / "mlp_results.png")


if __name__ == "__main__":
    main()
