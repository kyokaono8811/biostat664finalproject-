"""Redraw 03_missingness_by_variable.png with the cutoff line on DBP.

The published chart drew its line at 95%, the threshold used to *flag* barely measured
laboratory values, and starred every variable that was a candidate at that point. Neither
matches the feature rule the paper reports, so the line is moved onto DBP - the first variable
above the vitals that were kept - and the stars come off.

Everything is read from EDA/03_missingness_by_variable.csv, the table the notebook already
saved, so the 280 MB cache is not needed to regenerate the figure.

Run:  python redraw_missingness.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TABLE = HERE / "EDA" / "03_missingness_by_variable.csv"
FIGURE = HERE / "EDA" / "03_missingness_by_variable.png"
CUTOFF_AT = "DBP"

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
GROUP_COLORS = {"Vital sign": SERIES[0], "Laboratory": SERIES[1], "Demographic/time": SERIES[2]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 10, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def main():
    with TABLE.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row[""]]
    rows.sort(key=lambda row: float(row["missing_pct_all"]))
    names = [row[""] for row in rows]
    values = [float(row["missing_pct_all"]) for row in rows]
    cutoff = values[names.index(CUTOFF_AT)]

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(names, values, color=[GROUP_COLORS[row["group"]] for row in rows], height=0.72)
    ax.axvline(cutoff, color=INK2, lw=1, ls="--")
    ax.text(cutoff, len(rows) - 0.4, f"{CUTOFF_AT} {cutoff:.1f}% ", color=INK2,
            ha="right", va="bottom", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of patient-hours missing")
    ax.set_title("Missingness by variable")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()],
              GROUP_COLORS.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURE)
    below = [n for n, v in zip(names, values) if v < cutoff]
    print(f"line at {CUTOFF_AT} = {cutoff:.3f}%; {len(below)} variables below it: {below}")
    print(f"written: {FIGURE}")


if __name__ == "__main__":
    main()
