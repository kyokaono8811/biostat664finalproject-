"""Compare the four MAP-forecast notebooks after their 24-trial searches.

Each notebook writes one run directory under runs/map-forecast-trials/<name>/<timestamp>/ with a
trial_comparison.csv (24 rows: 8 grid points x 3 imputations). This reads the newest run of each,
picks the trial with the lowest validation RMSE, and prints the head-to-head table plus what each
model's search says about the imputation hyperparameter.
"""
import csv
import os
import json
from pathlib import Path

ROOT = Path(os.environ.get(
    "BIOSTAT664_RUNS",
    Path(__file__).resolve().parents[2] / "final_proj" / "runs")) / "map-forecast-trials"
# Six models: two architectures x three ways of handling the six-hour error structure. The first
# four come from their own notebook; the per-window covariance run fits both architectures in one
# notebook, so it is split by the architecture prefix its trial names carry.
MODELS = [("mlp-mse", "MLP · masked MSE", None),
          ("mlp-gaussian-ar1", "MLP · Gaussian AR(1)", None),
          ("per-window-cov", "MLP · per-window cov", "mlp"),
          ("gru-mse", "GRU · masked MSE", None),
          ("gru-gaussian-ar1", "GRU · Gaussian AR(1)", None),
          ("per-window-cov", "GRU · per-window cov", "gru")]


def newest_run(name):
    runs = sorted(p for p in (ROOT / name).glob("*") if (p / "trial_comparison.csv").exists())
    return runs[-1] if runs else None


def load(run):
    with (run / "trial_comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["rmse"] = float(row["validation_rmse_mmHg"])
        row["mae"] = float(row["validation_mae_mmHg"])
        parts = row["preset"].split("-")
        row.setdefault("imputation", parts[-5])
        row.setdefault("scheme", next(p for p in parts if p in ("pooled", "site")))
    return rows


def main():
    found = []
    for key, label, arch in MODELS:
        run = newest_run(key)
        if run is None:
            print(f"{label}: no completed run under {ROOT / key}")
            continue
        rows = load(run)
        if arch is not None:
            rows = [r for r in rows if r["preset"].startswith(f"{arch}-")]
        if not rows:
            print(f"{label}: run {run.name} holds no {arch} trials")
            continue
        best = min(rows, key=lambda r: r["rmse"])
        found.append((label, run, rows, best))

    print(f"\n{'model':<24} {'trials':>6} {'best val RMSE':>14} {'MAE':>7} {'imputation':>11} "
          f"{'width':>14} {'params':>9}")
    print("-" * 92)
    for label, _, rows, best in found:
        print(f"{label:<24} {len(rows):>6} {best['rmse']:>14.4f} {best['mae']:>7.4f} "
              f"{best['imputation']:>11} {best['hidden']:>14} {int(best['parameters']):>9,}")

    print("\nBest trial per imputation (validation RMSE, mmHg)")
    print(f"{'model':<24} {'masked':>10} {'ffill':>10} {'median':>10}   selected")
    print("-" * 72)
    for label, _, rows, best in found:
        cells = []
        for imp in ("masked", "ffill", "median"):
            group = [r["rmse"] for r in rows if r["imputation"] == imp]
            cells.append(f"{min(group):>10.4f}" if group else f"{'-':>10}")
        print(f"{label:<24} {' '.join(cells)}   {best['imputation']}")

    if found:
        winner = min(found, key=lambda f: f[3]["rmse"])
        print(f"\nLowest validation RMSE: {winner[0]} at {winner[3]['rmse']:.4f} mmHg "
              f"({winner[3]['preset']})")
        for label, run, _, best in found:
            print(f"  {label:<24} {run}")

    out = Path(__file__).resolve().parent / "four_model_comparison.json"
    out.write_text(json.dumps({label: {"run": str(run), "best": best, "n_trials": len(rows)}
                               for label, run, rows, best in found}, indent=2) + "\n")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
