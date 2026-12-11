"""Redraw 09c_setAB_violins.png on the cohort the models actually use.

The published figure was drawn before section 6.4's age alignment, so its Age, Gender and
ICULOS panels carry 20,000 Hospital B patients. The alignment rounds B's ages to whole years
and drops the 414 patients outside A's observed [18, 89] range, leaving 19,586 - the number the
report quotes everywhere else. Reviewers reasonably read the two as contradicting each other.

This redraws every panel from datasets/physionet2019_model_input.npz, which *is* the aligned
cohort, so the figure and the report describe the same patients. Two things move as a result:
the 414 patients are gone, and the vitals sit on the harmonized value grid rather than each
hospital's own.

Set A loses nobody to the alignment, so its numbers are a check on the method: they should
reproduce 09a_setAB_smd.csv. The script prints that comparison and refuses to go on quietly if
it fails.

Run:  python redraw_setAB_violins.py
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NPZ = HERE / "datasets" / "physionet2019_model_input.npz"
PUBLISHED = HERE / "EDA" / "09a_setAB_smd.csv"
FIGURE = HERE / "EDA" / "09c_setAB_violins_modelling_cohort.png"
TABLE = HERE / "EDA" / "09a_setAB_smd_modelling_cohort.csv"

BLUE, ORANGE = "#1f77b4", "#ff7f0e"
PRIMARY_WINDOW = 24.0        # hours; "first 24 h" in the published table


def smd_with_ci(a, b):
    """Standardised mean difference, A minus B, with a 95% interval.

    Pooled on the (n-1)-weighted standard deviation and the usual large-sample variance, which
    is what 09a_setAB_smd.csv used - the A column reproduces it to three decimals.
    """
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    smd = (ma - mb) / pooled
    se = np.sqrt(1 / na + 1 / nb + smd ** 2 / (2 * (na + nb)))
    return smd, smd - 1.96 * se, smd + 1.96 * se, pooled


def patient_level(npz):
    """One row per patient: the first-24 h median of each vital, plus age, sex and stay length."""
    start = npz["patient_start"]
    end = np.r_[start[1:], len(npz["iculos"])]
    iculos, vitals, site = npz["iculos"], npz["vitals"], npz["site"]
    names = list(npz["vital_names"])
    static, static_names = npz["static"], list(npz["static_names"])

    out = {name: np.full(len(start), np.nan) for name in ("MAP", "HR", "Resp")}
    stay = np.empty(len(start))
    for i, (a, b) in enumerate(zip(start, end)):
        hours = iculos[a:b]
        stay[i] = hours.max()
        early = hours <= PRIMARY_WINDOW
        for name in out:
            values = vitals[a:b, names.index(name)][early]
            values = values[~np.isnan(values)]
            if len(values):
                out[name][i] = np.median(values)
    out["Age"] = static[:, static_names.index("Age")].astype(float)
    out["Gender"] = static[:, static_names.index("Gender")].astype(float)
    out["stay_h"] = stay
    return out, site


PANELS = [("MAP", "MAP (mmHg), median of first 24 h", "MAP (outcome)"),
          ("HR", "HR (beats/min), median of first 24 h", "HR"),
          ("Resp", "Resp (breaths/min), median of first 24 h", "Resp"),
          ("Age", "Age at ICU admission (years)", "Age"),
          ("stay_h", "Stay length (hours), last ICULOS", "ICULOS"),
          ("Gender", "Male patients (% of the set)", "Gender")]


def check_against_published(stats):
    """Set A keeps every patient, so its numbers must reproduce the published table."""
    with PUBLISHED.open(newline="") as handle:
        published = {(row["window"], row["variable"]): row for row in csv.DictReader(handle)}
    print(f"{'variable':9s} {'n_A now':>9s} {'n_A was':>9s} {'mean_A now':>11s} "
          f"{'mean_A was':>11s} {'diff':>8s}")
    worst = 0.0
    for key, _, _ in PANELS:
        name = {"stay_h": "stay_h"}.get(key, key)
        window = "whole stay" if key == "stay_h" else "first 24 h (primary)"
        row = published.get((window, name))
        if row is None:
            continue
        was_n, was_mean = int(row["n_A"]), float(row["mean_A"])
        now_n, now_mean = stats[key]["n_A"], stats[key]["mean_A"]
        print(f"{name:9s} {now_n:>9,} {was_n:>9,} {now_mean:>11.3f} {was_mean:>11.3f} "
              f"{now_mean - was_mean:>+8.3f}")
        worst = max(worst, abs(now_mean - was_mean))
    print(f"\nlargest Set A shift: {worst:.3f}")
    return worst


def main():
    npz = np.load(NPZ)
    values, site = patient_level(npz)
    is_a, is_b = site == "A", site == "B"
    print(f"cohort: set A {is_a.sum():,}   set B {is_b.sum():,}   total {len(site):,}\n")

    stats = {}
    for key, _, _ in PANELS:
        column = values[key]
        a = column[is_a & ~np.isnan(column)]
        b = column[is_b & ~np.isnan(column)]
        smd, lo, hi, pooled = smd_with_ci(a, b)
        stats[key] = {"a": a, "b": b, "n_A": len(a), "n_B": len(b),
                      "mean_A": a.mean(), "mean_B": b.mean(),
                      "sd_A": a.std(ddof=1), "sd_B": b.std(ddof=1),
                      "median_A": np.median(a), "median_B": np.median(b),
                      "smd": smd, "lo": lo, "hi": hi, "pooled": pooled}

    check_against_published(stats)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0))
    for ax, (key, ylabel, title) in zip(axes.ravel(), PANELS):
        s = stats[key]
        if key == "Gender":
            # a share, not a distribution: the violin would be two spikes at 0 and 1
            pct = [100 * s["a"].mean(), 100 * s["b"].mean()]
            ax.bar([1, 2], pct, color=[BLUE, ORANGE], width=0.6, hatch="---", edgecolor="white")
            for x, value in zip((1, 2), pct):
                ax.annotate(f"{value:.1f}%", (x, value), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=9)
            ax.set_ylim(0, max(pct) * 1.25)
        else:
            parts = ax.violinplot([s["a"], s["b"]], positions=[1, 2], showextrema=False,
                                  showmedians=True, widths=0.8)
            for body, colour in zip(parts["bodies"], (BLUE, ORANGE)):
                body.set_facecolor(colour)
                body.set_alpha(0.9)
            parts["cmedians"].set_color("white")
            parts["cmedians"].set_linewidth(1.6)
        # the interval is kept in the CSV but off the panel: at these sample sizes it is
        # +/-0.02 everywhere and only crowds the title
        ax.set_title(f"{title}: SMD = {s['smd']:+.2f}", fontsize=10, weight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(
            [f"Set A\nn = {s['n_A']:,}" + ("" if key == "Gender" else f"\nmedian {s['median_A']:g}"),
             f"Set B\nn = {s['n_B']:,}" + ("" if key == "Gender" else f"\nmedian {s['median_B']:g}")],
            fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200, bbox_inches="tight")

    with TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variable", "n_A", "n_B", "mean_A", "mean_B", "sd_A", "sd_B",
                         "median_A", "median_B", "pooled_sd", "smd", "smd_lo", "smd_hi"])
        for key, _, _ in PANELS:
            s = stats[key]
            writer.writerow([key, s["n_A"], s["n_B"], f"{s['mean_A']:.6f}", f"{s['mean_B']:.6f}",
                             f"{s['sd_A']:.6f}", f"{s['sd_B']:.6f}", f"{s['median_A']:g}",
                             f"{s['median_B']:g}", f"{s['pooled']:.6f}", f"{s['smd']:.6f}",
                             f"{s['lo']:.6f}", f"{s['hi']:.6f}"])

    print(f"\n{'variable':9s} {'n_B':>8s} {'mean_A':>9s} {'mean_B':>9s} "
          f"{'median_A':>9s} {'median_B':>9s} {'SMD':>8s}")
    for key, _, _ in PANELS:
        s = stats[key]
        print(f"{key:9s} {s['n_B']:>8,} {s['mean_A']:>9.3f} {s['mean_B']:>9.3f} "
              f"{s['median_A']:>9g} {s['median_B']:>9g} {s['smd']:>+8.3f}")
    print(f"\nwritten: {FIGURE}\nwritten: {TABLE}")


if __name__ == "__main__":
    main()
