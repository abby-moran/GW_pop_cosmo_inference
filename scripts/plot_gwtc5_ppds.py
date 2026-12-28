"""Reproduce the GWTC-5 population comparisons in Figures 2 and 4.

Adapted from scripts/figure_scripts/make_fig_2.ipynb. Both the fitted
populations and the LVK reference use pointwise central 90% intervals.
"""
import argparse
from functools import partial
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np


REDSHIFT = 0.2
LVK_FILE = Path("scripts/popsummary_files") / (
    "gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_"
    "redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_"
    "spin_orientation_popsummary_result.h5"
)
# (pairing, include spins)
RUNS = {
    ("q", True): "GWTC5_112/GWTC5_cosmo_e_q_spinfull.nc",
    ("mt", True): "GWTC5_112/GWTC5_cosmo_e_mt_spinfull.nc",
    ("q", False): "GWTC5_95/GWTC5_cosmo_e_q.nc",
    ("mt", False): "GWTC5_95/GWTC5_cosmo_e_mt.nc",
}


def summarize(grid, rates):
    """Return grid, lower bound, median and upper bound across draws."""
    lo, median, hi = np.percentile(rates, [5, 50, 95], axis=0)
    if not np.isfinite([lo, median, hi]).all():
        raise ValueError("Non-finite posterior rate percentiles")
    return grid, lo, median, hi


def load_lvk(path):
    """Evaluate the Default BBH rates at the same redshift as the fitted models."""
    bands = {}
    with h5py.File(path, "r") as f:
        names = list(f.attrs["hyperparameters"].astype(str))
        lamb = f["posterior/hyperparameter_samples"][:, names.index("lamb")]
        factor = (1 + REDSHIFT) ** lamb[:, None]
        for key, name in (("m1", "mass_1"), ("q", "mass_ratio")):
            group = f["posterior/rates_on_grids/" + name]
            grid = group["positions"][...].ravel()
            bands[key] = summarize(grid, group["rates"][...] * factor)
    return bands


def load_models(runs_dir):
    """Use the notebook's draw order, grids and marginalization at fixed z."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import jax
    import jax.numpy as jnp
    import intensity_models_fast as im

    @partial(jax.jit, static_argnames=("pairing", "axis"))
    def marginal(sample, mass, q, pairing, axis):
        sample = {**sample, **im.get_deterministic_parameters(sample)}
        model = im.build_population_model(sample, pairing=pairing)
        log_rate = jax.vmap(lambda m: jax.vmap(lambda r: model(m, r, REDSHIFT))(q))(mass)
        plane = jnp.exp(log_rate.reshape((mass.size, q.size)))
        return sample["R"] * jnp.trapezoid(plane, q if axis == 1 else mass, axis=axis)

    models = {}
    for (pairing, spins), filename in RUNS.items():
        with h5py.File(runs_dir / filename, "r") as f:
            post = f["posterior"]
            # Keep scalar samples only, flattening in chain, draw order.
            params = {k: v[...].ravel() for k, v in post.items() if v.shape == post["h"].shape}
        indices = np.random.default_rng(0).choice(len(params["h"]), 200, replace=False)
        samples = [{k: v[i] for k, v in params.items()} for i in indices]

        # The integration grid for each marginal differs from its plotting grid.
        mass, q = np.linspace(.1, 100, 250), np.linspace(.001, .999, 80)
        dm = [marginal(s, mass, q, pairing, axis=1) for s in samples]
        bands = {"m1": summarize(mass, np.asarray(dm))}
        if spins:  # Only Figure 2 has a mass-ratio panel.
            mass, q = np.linspace(1, 200, 100), np.linspace(.01, .999, 200)
            dq = [marginal(s, mass, q, pairing, axis=0) for s in samples]
            bands["q"] = summarize(q, np.asarray(dq))
        models[pairing, spins] = bands
    return models


def draw(ax, band, label, color, *, fill=None, alpha=.3, style="-"):
    grid, lo, median, hi = band
    ax.plot(grid, median, label=label, color=color, lw=2, ls=style, zorder=5)
    ax.fill_between(grid, lo, hi, color=fill or color, alpha=alpha, zorder=4)


def mass_axis(ax, size, ticks):
    ax.axvspan(0, 8.5, color="grey", alpha=.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\mathdefault{m}_1\ [M_\odot]$", fontsize=size)
    ax.set_ylabel(r"$\frac{\mathdefault{d}\mathcal{R}}{\mathdefault{d}m_1}|_{(z=0.2)}"
                  r"\ [\mathdefault{Gpc}^{-3}\mathdefault{yr}^{-1}M_\odot^{-1}]$", fontsize=size)
    ax.set_xlim(5, 100)
    ax.set_ylim(.004, 22)
    ax.grid(alpha=.45)
    ax.tick_params(labelsize=ticks)


def plot_figures(models, lvk):
    """Draw the LVK comparison and the with/without-spin comparison."""
    fig2, (mass, ratio) = plt.subplots(1, 2, figsize=(16, 6.5))
    fig2.suptitle(r"GWTC${-}5.0$", fontsize=25, y=1.001)
    for ax, key in ((mass, "m1"), (ratio, "q")):
        draw(ax, lvk[key], r"$\mathdefault{LVK\ Default\ BBH}$", "hotpink")
        draw(ax, models["q", True][key], r"$q$ pairing", "royalblue", fill="dodgerblue")
        draw(ax, models["mt", True][key], r"$m_t$ pairing", "forestgreen", alpha=.2)
    mass_axis(mass, 25, 22)
    ratio.axvspan(0, .16, color="grey", alpha=.3)
    ratio.set_yscale("log")
    ratio.set_xlabel(r"$q$", fontsize=25)
    ratio.set_ylabel(r"$\frac{\mathdefault{d}\mathcal{R}}{\mathdefault{d}q}|_{(z=0.2)}"
                     r"\ [\mathdefault{Gpc}^{-3}\mathdefault{yr}^{-1}]$", fontsize=25)
    ratio.yaxis.set_label_position("right")
    ratio.yaxis.tick_right()
    ratio.set_xlim(0, 1)
    ratio.set_ylim(1, 200)
    ratio.set_xticks([.25, .5, .75])
    ratio.set_yticks([1, 10, 100])
    ratio.grid(alpha=.45)
    ratio.tick_params(labelsize=22)
    fig2.legend(*mass.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .99),
                ncol=3, frameon=False, fontsize=25)

    fig4, ax = plt.subplots(figsize=(9, 6.5))
    draw(ax, models["q", False]["m1"], r"$q$ pairing, no spins", "hotpink")
    draw(ax, models["q", True]["m1"], r"$q$ pairing", "royalblue", fill="dodgerblue")
    draw(ax, models["mt", False]["m1"], r"$m_t$ pairing, no spins", "darkorange", style="--")
    draw(ax, models["mt", True]["m1"], r"$m_t$ pairing", "forestgreen", alpha=.2, style="--")
    mass_axis(ax, 27, 23)
    fig4.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.45, 1.1),
                labelspacing=.15, columnspacing=28/27, ncol=2, frameon=False, fontsize=27)
    return fig2, fig4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Directory containing GWTC5_112 and GWTC5_95")
    parser.add_argument("--lvk", type=Path, default=LVK_FILE, help="GWTC-5 Default BBH PopSummary file")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    lvk = load_lvk(args.lvk)
    models = load_models(args.runs_dir)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "font.size": 22,
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "text.usetex": False})
    fig2, fig4 = plot_figures(models, lvk)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig2, "PPDs.pdf"), (fig4, "spin_PPD.pdf")):
        fig.savefig(args.output_dir / name, bbox_inches="tight", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
