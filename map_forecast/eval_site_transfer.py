"""Score a site-trained model on its own held-out patients and on the other hospital.

The A -> B study trains inside one hospital and holds the other out entirely. The notebook reports
RMSE on both, but the hypotension metrics were only ever computed on the training hospital's
validation split - the one that chose the checkpoint. This fills in the rest:

    threshold      chosen by maximising F1 on the training hospital's *validation* windows, then
                   applied unchanged to every other cohort. Re-maximising on each cohort would
                   make each number the top of its own curve rather than a measurement.
    covariance     read from the model, which emits one per window, so nothing is fitted here.
    cohorts        "validation" (for reference), "test" (same hospital, held out of selection)
                   and "external" (the whole other hospital).

AUPRC is reported with the event rate beside it: its no-skill floor *is* the event rate, and the
two hospitals differ by roughly a factor of two, so the raw numbers are not comparable on their own.

Run:  python eval_site_transfer.py <run folder> [<run folder> ...]
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "mlp_gru_per_window_cov.ipynb"
THRESHOLD_SUBSETS = ("all windows", "early warning")


def notebook_namespace(train_site):
    os.environ["BIOSTAT664_SCHEMES"] = "site"
    os.environ["BIOSTAT664_TRAIN_SITE"] = train_site
    cells = [''.join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
             if c["cell_type"] == "code"]
    ns = {"__name__": "__nb__"}
    for index in (0, 1, 2, 3, 4):
        exec(compile(cells[index], f"cell{index}", "exec"), ns)
    exec(compile(cells[5], "cell5", "exec"), ns)
    body = cells[6]
    exec(compile(body[:body.index("trial_rows = ")], "cell6", "exec"), ns)
    exec(compile(cells[7], "cell7", "exec"), ns)
    source = cells[8]
    exec(compile(source[:source.index("def evaluate_probability")], "cell8", "exec"), ns)
    return ns


def cohort(ns, role, scheme, imputation, lookback):
    """Table and raw future MAP for one cohort, standardised with the training statistics."""
    parts = ns["split_for"](scheme)
    stays = parts["val"] if role == "validation" else parts[role]
    if not stays:
        return None
    ns["LOOKBACK"] = lookback
    table, _ = ns["build_table"](stays, parts["stats"], imputation)
    future, current = ns["raw_future_map"](stays)
    observed = np.isfinite(future)
    event = (np.where(observed, future, np.inf) < ns["THRESHOLD_MMHG"]).any(axis=1)
    early = np.isfinite(current) & (current >= ns["THRESHOLD_MMHG"])
    return table, future, observed, event, early


def score(run):
    run = Path(run)
    train_site = "B" if run.parent.name.endswith("-b") else "A"
    other = "A" if train_site == "B" else "B"
    ns = notebook_namespace(train_site)

    rows, thresholds = [], {}
    for checkpoint_path in sorted(run.glob("*/per_window_cov.pt")):
        import torch
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["metadata"]["settings"]
        scheme, imputation, lookback = config["scheme"], config["imputation"], config["lookback"]
        model = ns["make_model"](config).to(ns["DEVICE"])
        model.load_state_dict(checkpoint["state_dict"])

        for role in ("validation", "test", "external"):
            built = cohort(ns, role, scheme, imputation, lookback)
            if built is None:
                continue
            table, future, observed, event, early = built
            mu, covariance = ns["predict_with_covariance"](model, table)
            probability = ns["probability_below"](mu, observed, covariance)
            where = {"all windows": np.ones(len(event), dtype=bool), "early warning": early}
            for subset, keep in where.items():
                key = (checkpoint_path.parent.name, subset)
                if role == "validation":
                    scores = ns["classification_scores"](probability[keep], event[keep])
                    thresholds[key] = scores["f1_threshold"]
                else:
                    scores = ns["classification_scores"](probability[keep], event[keep],
                                                         threshold=thresholds[key])
                evaluated = train_site if role != "external" else other
                rows.append({"trial": checkpoint_path.parent.name, "train_site": train_site,
                             "cohort": role, "evaluated_on": evaluated, "subset": subset,
                             **scores})
                print(f"  {role:<10} on {evaluated}  {subset:<14} "
                      f"event {scores['event_rate']:.4f}  AUPRC {scores['auprc']:.4f}  "
                      f"lift {scores['auprc'] / scores['event_rate']:.2f}x", flush=True)

    if rows:
        with (run / "transfer_probability.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "per_horizon"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"written: {run / 'transfer_probability.csv'}")


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print(f"\n######## {run} ########", flush=True)
        score(run)
