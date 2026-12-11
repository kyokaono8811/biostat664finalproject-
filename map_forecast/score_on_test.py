"""Score every saved checkpoint on the held-out test patients, without retraining.

Validation chose the checkpoint and the early-stopping epoch, so it is the right axis for the
figures that *select* a grid point or a lookback - picking on test would make the reported number
optimistic and the test set no longer independent. It is the wrong axis for the figures that
*report* how good the chosen model is. Those need the test split, which the notebooks reserved
but never evaluated.

The weights are already on disk, so this rebuilds each notebook's data and model code, loads each
checkpoint, and evaluates it on the test cohort standardised with that trial's own training
statistics. Each trial gains a "test" block in summary.json and the run gains test_comparison.csv.

Run:  python score_on_test.py            (all runs)
      python score_on_test.py mlp-mse    (one)
"""
import csv
import inspect
import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "final_proj" / "runs" / "map-forecast-trials"

# run folder -> (notebook, checkpoint file). The per-window notebook scores its own test cohort.
SOURCES = {"mlp-mse": ("mlp_masked_mse", "mlp_mse.pt"),
           "gru-mse": ("gru_masked_mse", "gru_mse.pt"),
           "mlp-gaussian-ar1": ("mlp_gaussian_ar1", "mlp_gaussian_ar1.pt"),
           "gru-gaussian-ar1": ("gru_gaussian_ar1", "gru_gaussian_ar1.pt"),
           "per-window-cov": ("mlp_gru_per_window_cov", "per_window_cov.pt")}


def notebook_namespace(name):
    """The notebook's imports, parameters, data and model code - everything but the training."""
    cells = [''.join(c["source"]) for c in json.loads((HERE / f"{name}.ipynb").read_text())["cells"]
             if c["cell_type"] == "code"]
    ns = {"__name__": "__nb__"}
    for index in (0, 1, 2, 3, 4):
        exec(compile(cells[index], f"{name}:{index}", "exec"), ns)
    return ns


def newest_real_run(folder):
    runs = sorted(p for p in folder.glob("*") if (p / "trial_comparison.csv").exists())
    return runs[-1] if runs else None


def test_table(ns, scheme, imputation, lookback, cache={}):
    """The test cohort, standardised with the training statistics of this scheme."""
    key = (id(ns), scheme, imputation, lookback)
    if key not in cache:
        ns["LOOKBACK"] = lookback
        parts = ns["split_for"](scheme)
        stats = parts["stats"] if isinstance(parts, dict) else parts[3]
        stays = [ns["stay_at"](index) for index in ns["splits_for"](scheme)["test"]]
        cache[key] = (ns["build_table"](stays, stats, imputation)[0], len(stays))
    return cache[key]


def build_model(ns, config):
    for name in ("make_model", "GRUForecast"):
        if name in ns:
            return ns[name](config)
    raise SystemExit("no model constructor in this notebook")


def score(run_name):
    notebook, checkpoint_name = SOURCES[run_name]
    folder = newest_real_run(RUNS / run_name)
    if folder is None:
        print(f"{run_name}: no finished run")
        return
    ns = notebook_namespace(notebook)
    takes_gaussian = len(inspect.signature(ns["evaluate"]).parameters) == 3

    rows = []
    for path in sorted(folder.glob(f"*/{checkpoint_name}")):
        summary = json.loads((path.parent / "summary.json").read_text())
        config = summary["settings"]
        data, n_stays = test_table(ns, config["scheme"], config["imputation"], config["lookback"])
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        model = build_model(ns, config).to(ns["DEVICE"])
        model.load_state_dict(checkpoint["state_dict"])
        loader = ns["TensorBatches"](data, batch_size=config["batch_size"])
        if takes_gaussian:
            gaussian = ns["GaussianAR1"]().to(ns["DEVICE"])
            gaussian.load_state_dict(checkpoint["covariance_state_dict"])
            scores = ns["evaluate"](model, gaussian, loader)
        else:
            scores = ns["evaluate"](model, loader)

        summary["test"] = scores
        summary["test_rows"] = len(data)
        (path.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        rows.append({"preset": path.parent.name, "lookback": config["lookback"],
                     "test_rmse_mmHg": scores["rmse"], "test_mae_mmHg": scores["mae"],
                     "validation_rmse_mmHg": summary["validation"]["rmse"],
                     "test_rows": len(data), "test_stays": n_stays})
        print(f"  {path.parent.name:<52} validation {summary['validation']['rmse']:.4f}"
              f"   test {scores['rmse']:.4f}", flush=True)

    if rows:
        with (folder / "test_comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        gap = sum(r["test_rmse_mmHg"] - r["validation_rmse_mmHg"] for r in rows) / len(rows)
        print(f"{run_name}: {len(rows)} trials scored, test minus validation {gap:+.4f} mmHg "
              f"on average -> {folder / 'test_comparison.csv'}")


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SOURCES)
    for name in wanted:
        print(f"\n######## {name} ########", flush=True)
        score(name)
