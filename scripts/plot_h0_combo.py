"""Plot the O5 and Cosmic Explorer Hubble forecasts (Figure 11).

Adapted from the H0 interval panels in runs/CE_109/post_run_plots.ipynb.
Run from the repository root with the saved NetCDF files under runs/:
    python scripts/plot_h0_combo.py --output h0_combo.pdf
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import seaborn as sns


# (label, H0, standard error in the same units, color)
REFERENCES = [
    ("Planck 2018", 67.4, 0.5, "red"),
    ("SH0ES 2022", 73.04, 1.04, "hotpink"),  # Riess et al. (2022), baseline
]

LOW_FIXED = r"$\dot{m}_{\mathrm{low}}=0,\ \dot{m}_{\mathrm{tr}}$ free"
O5_RUNS = [
    (LOW_FIXED, "end_O5_98/O5_ne_cosmo.nc"),
]
CE_RUNS = [
    (LOW_FIXED, "CE_1013/CE_cosmo_e.nc"),
    (r"$[\dot{m}_{\mathrm{low}},\ \dot{m}_{\mathrm{tr}}]$ free", "CE_1013/CE_ne_cosmo_2evo.nc"),
    (r"$[w,\ \Omega_m]$ free, $\dot{m}_{\mathrm{low}}=0$", "CE_1013/CE_fullcosmo.nc"),
    (r"$[w,\ \Omega_m, \dot{m}_{\mathrm{low}}]$ free", "CE_1013/CE_fullcosmo_2evo.nc"),
]

# External forecasts in percent, rescaled to the target count or observing time.
O5_FORECASTS = [
    ("Farr et al. (2019)", 2.9),
    ("Bertheas et al. (2026)", 14.6 * np.sqrt(1500 / 9000)),
]
CE_FORECASTS = [("Chen et al. (2024)", 2.199 / np.sqrt(5))]


def fractional_intervals(path, scale):
    """Signed 5th, 16th, 84th and 95th percentile offsets in percent."""
    with h5py.File(path, "r") as f:
        # H0 = 100 h, so the unit conversion cancels in the fractional offsets.
        h = f["posterior/h"][...].astype(float)
    if not h.size or not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError(f"Expected finite positive posterior/h samples in {path}")
    p05, p16, median, p84, p95 = np.percentile(h, [5, 16, 50, 84, 95])
    return 100 * scale * (np.array([p05, p16, p84, p95]) - median) / median


def plot_panel(ax, runs_dir, runs, forecasts, *, title, scale, limit, marker):
    labels = [row[0] for row in REFERENCES + forecasts + runs]
    y = len(labels) - 1
    for _, value, error, color in REFERENCES:
        width = 100 * error / value
        ax.axvspan(-width, width, color=color, alpha=0.15, zorder=0)
        ax.errorbar(0, y, xerr=width, fmt="o", color=color, alpha=0.9,
                    lw=4, markersize=7.5, capsize=5.5, zorder=4)
        y -= 1

    for _, width in forecasts:
        ax.hlines(y, -width, width, color="black", lw=3.8, alpha=0.8)
        ax.vlines([-width, width], y - 0.1, y + 0.1, color="black", lw=3.5, alpha=0.8)
        ax.plot(0, y, marker=marker, color="black", markersize=6, alpha=0.8)
        y -= 1

    for (_, filename), color in zip(runs, sns.color_palette("colorblind", len(runs))):
        lo90, lo68, hi68, hi90 = fractional_intervals(runs_dir / filename, scale)
        ax.plot([lo90, hi90], [y, y], color=color, alpha=0.3, lw=5.5,
                solid_capstyle="round", zorder=2)
        ax.errorbar(0, y, xerr=[[-lo68], [hi68]], fmt="o", color=color,
                    lw=4, markersize=7.5, capsize=5.5, zorder=3)
        y -= 1

    ax.set_yticks(range(len(labels) - 1, -1, -1), labels, fontsize=22)
    ax.set_title(title, fontsize=23)
    ax.axvline(0, color="gray", lw=1.2, linestyle="--", zorder=1)
    ax.grid(axis="x", alpha=0.3)
    # Leave room for the round caps, including if updated chains have wider tails.
    limit = max(limit, np.ceil(1.02 * max(abs(ax.dataLim.intervalx))))
    ax.set_xlim(-limit, limit)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.tick_params(axis="x", labelsize=22, length=8)


def plot_h_interval_panel(runs_dir):
    """Draw the two panels with separate, labeled percentage scales."""
    fig, (o5, ce) = plt.subplots(2, 1, figsize=(8, 12))
    plot_panel(o5, runs_dir, O5_RUNS, O5_FORECASTS, title="End of O5",
               scale=1, limit=10, marker="D")
    plot_panel(ce, runs_dir, CE_RUNS, CE_FORECASTS, title="CE/Next Generation",
               scale=np.sqrt(9000 / 300000), limit=6, marker="s")
    ce.set_xlabel(r"$\Delta H_0/H_0\ [\%]$", fontsize=22)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Directory containing end_O5_98/ and CE_1013/")
    parser.add_argument("--output", type=Path, default=Path("h0_combo.pdf"))
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "text.usetex": False})
    figure = plot_h_interval_panel(args.runs_dir)
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)
