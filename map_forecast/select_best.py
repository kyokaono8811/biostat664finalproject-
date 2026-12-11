"""Carry the winning configuration from the MSE search into the three single-trial notebooks.

The search lives in the two masked-MSE notebooks. Everything else - Gaussian AR(1) and the
per-window covariance - is a claim about the *error structure*, not about the architecture, so it
is trained once on the configuration the MSE search already chose. Fixing the configuration is
what makes the comparison a comparison: if AR(1) also re-searched its own hyperparameters, a win
could be nothing more than a luckier grid point.

This reads each MSE run's trial_comparison.csv, takes the lowest validation RMSE per architecture,
and writes that trial's name into the dependent notebooks as a literal TRIALS_TO_RUN, so the file
itself records which configuration was used.

Run:  python select_best.py [--check]
"""
import csv
import json
import re
import sys
from pathlib import Path

# The assignment may already be a multi-line tuple written by an earlier run, so the pattern
# matches either a parenthesised block or a single line, plus any trailing comment.
TRIALS_STATEMENT = re.compile(r"^TRIALS_TO_RUN = (?:\([^)]*\)|[^\n]*)[^\n]*\n",
                              re.MULTILINE)

HERE = Path(__file__).resolve().parent
RUNS = Path(__file__).resolve().parents[2] / "final_proj" / "runs" / "map-forecast-trials"
SEARCHES = {"mlp": "mlp-mse", "gru": "gru-mse"}
# which notebooks take which architecture's winner; the per-window notebook fits both
DEPENDENTS = {"mlp_gaussian_ar1": ["mlp"], "gru_gaussian_ar1": ["gru"],
              "mlp_gru_per_window_cov": ["mlp", "gru"]}


def lookback_of(preset):
    return int(next(part for part in preset.split("-") if part.startswith("lb"))[2:])


def trials_statement_span(source):
    """Character range of the whole `TRIALS_TO_RUN = ...` statement, brackets balanced."""
    start = source.find("TRIALS_TO_RUN = ")
    if start < 0:
        return None
    depth, index = 0, start
    while index < len(source):
        character = source[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "\n" and depth == 0:
            index += 1
            break
        index += 1
    while index < len(source) and source[index - 1] != "\n":      # take any trailing comment
        index += 1
    return start, index


def is_real_run(folder):
    """A finished search, not a one-epoch smoke run.

    Smoke runs write the same files into the same place and some of them carry a *newer*
    timestamp than the real searches, so taking the newest folder is not safe. A smoke trial is
    capped at one epoch, which is what separates them. Without this check the MLP's dependent
    notebooks were handed the smoke run's first grid point instead of the search winner.
    """
    for summary in folder.glob("*/summary.json"):
        return json.loads(summary.read_text()).get("settings", {}).get("max_epochs", 0) > 1
    return False


def best_trials(arch):
    """The lowest-RMSE trial at each history length, shortest first.

    RMSE barely separates the lookbacks - about 0.1 mmHg across 6 to 24 hours - so the choice is
    left to the hypotension metrics and to how early in a stay each window can start warning.
    Every downstream notebook is therefore fitted at all four, not only at the RMSE winner.
    """
    runs = sorted(p for p in (RUNS / SEARCHES[arch]).glob("*")
                  if (p / "trial_comparison.csv").exists() and is_real_run(p))
    if not runs:
        raise SystemExit(f"No finished search under {RUNS / SEARCHES[arch]}; run the MSE notebook first.")
    with (runs[-1] / "trial_comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    best = {}
    for row in sorted(rows, key=lambda r: float(r["validation_rmse_mmHg"])):
        best.setdefault(lookback_of(row["preset"]), row)
    return runs[-1], [best[lookback] for lookback in sorted(best)]


def main():
    check = "--check" in sys.argv
    # --arch X updates only the notebooks that need X alone, so an architecture whose search has
    # finished does not sit waiting for the other one. The per-window notebook fits both, so it
    # is left to a later call that can see both searches.
    only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--arch=")), None)
    archs_wanted = [only] if only else list(SEARCHES)
    winners = {}
    for arch in archs_wanted:
        run, best = best_trials(arch)
        winners[arch] = best
        print(f"{arch}: {len(best)} configuration(s) from {run.name}")
        for row in best:
            print(f"    lookback {lookback_of(row['preset']):>2}  "
                  f"validation RMSE {float(row['validation_rmse_mmHg']):.4f} mmHg  {row['preset']}")

    for notebook, archs in DEPENDENTS.items():
        if any(arch not in winners for arch in archs):
            continue
        # the per-window notebook prefixes its trial names with the architecture; the others do not
        names = [f"{arch}-{row['preset']}" if len(archs) > 1 else row["preset"]
                 for arch in archs for row in winners[arch]]
        # written inside the environment-variable fallback, not in place of it: the notebooks
        # keep BIOSTAT664_TRIALS and BIOSTAT664_ALL_TRIALS as overrides, and replacing the whole
        # statement with a bare tuple silently removed them.
        literal = ("TRIALS_TO_RUN = (tuple(_named) if _named\n"
                   "                 else ALL_TRIALS if os.environ.get(\"BIOSTAT664_ALL_TRIALS\")\n"
                   "                 else (\n"
                   + "".join(f'                     "{n}",\n' for n in names)
                   + "                 ))     # chosen by the masked-MSE search\n")
        path = HERE / f"{notebook}.ipynb"
        nb = json.loads(path.read_text())
        hit = 0
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            # The statement may be a multi-line tuple from an earlier run, or a conditional
            # expression with nested calls. A regex cannot see the end of either, so the extent
            # is found by balancing brackets from the "=" to the end of the statement.
            span = trials_statement_span(src)
            if span is None:
                continue
            start, end = span
            cell["source"] = (src[:start] + literal + src[end:]).splitlines(keepends=True)
            cell["outputs"], cell["execution_count"] = [], None
            hit += 1
        assert hit == 1, f"{notebook}: TRIALS_TO_RUN found in {hit} cells"
        if not check:
            path.write_text(json.dumps(nb, indent=1) + "\n")
        print(f"  {notebook}: {len(names)} trial(s) -> {', '.join(names)}")
    print("\n(dry run, nothing written)" if check else "\nnotebooks updated")


if __name__ == "__main__":
    main()
