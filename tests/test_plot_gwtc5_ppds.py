"""Check the GWTC-5 comparison plots without the posterior files."""

import tempfile
import unittest
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_gwtc5_ppds import load_lvk, plot_figures, summarize


class GWTC5BandsTest(unittest.TestCase):
    def test_lvk_redshift_scaling_before_percentiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "popsummary.h5"
            with h5py.File(path, "w") as f:
                f.attrs["hyperparameters"] = [b"alpha", b"lamb"]
                f["posterior/hyperparameter_samples"] = [[3., 0.], [3., 1.]]
                for name, grid in (("mass_1", [10., 35.]), ("mass_ratio", [.5, 1.])):
                    group = f.create_group("posterior/rates_on_grids/" + name)
                    group["positions"] = [grid]
                    group["rates"] = [[1., 8.], [5., 5.]]
            lvk = load_lvk(path)

        # At z=0.2 the second draw becomes [6, 6], reversing the rank by column.
        for key, grid in (("m1", [10., 35.]), ("q", [.5, 1.])):
            np.testing.assert_allclose(lvk[key], [grid, [1.25, 6.1], [3.5, 7.], [5.75, 7.9]])

    def test_pointwise_90_percent_bands_and_medians(self):
        grids = {"m1": np.array([8., 10., 35.]), "q": np.array([.2, .5, .9])}
        # With 101 draws, the 5th and 95th percentiles are exact order statistics.
        draws = np.linspace(0, 1, 101)[:, None] ** 2 * np.array([1., 2., 3.])

        def curves(offset):
            return {key: summarize(x, draws + offset) for key, x in grids.items()}

        models = {("q", False): curves(2), ("q", True): curves(3),
                  ("mt", False): curves(4), ("mt", True): curves(5)}
        fig2, fig4 = plot_figures(models, curves(1))
        self.addCleanup(plt.close, fig2)
        self.addCleanup(plt.close, fig4)

        panels = [(fig2.axes[0], "m1", [1, 3, 5]), (fig2.axes[1], "q", [1, 3, 5]),
                  (fig4.axes[0], "m1", [2, 3, 4, 5])]
        for ax, key, offsets in panels:
            # fill_between uses collections, while the gray excluded region is a patch.
            for line, band, offset in zip(ax.lines, ax.collections, offsets, strict=True):
                grid = grids[key]
                np.testing.assert_allclose(line.get_xdata(), grid)
                np.testing.assert_allclose(line.get_ydata(), draws[50] + offset)
                x, y = band.get_paths()[0].vertices.T
                for i, point in enumerate(grid):
                    values = y[x == point]
                    np.testing.assert_allclose([values.min(), values.max()],
                                               draws[[5, 95], i] + offset)
        self.assertEqual([line.get_linestyle() for line in fig4.axes[0].lines],
                         ["-", "-", "--", "--"])
