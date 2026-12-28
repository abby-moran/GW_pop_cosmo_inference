"""Check Figure 11 with small synthetic posterior groups, without the run files."""

import tempfile
import unittest
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_h0_combo import CE_RUNS, O5_RUNS, fractional_intervals, plot_h_interval_panel


class HubbleIntervalsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Median h = 0.7. Choose a CE 95th percentile near the edge at +5.77%.
        for runs, spread in [(O5_RUNS, 0.10), (CE_RUNS, 0.37)]:
            for _, name in runs:
                path = self.root / name
                path.parent.mkdir(exist_ok=True)
                with h5py.File(path, "w") as f:
                    f["posterior/h"] = 0.7 * (1 + np.linspace(-spread, spread, 101)[None, :])

    def test_relative_percentiles(self):
        offsets = fractional_intervals(self.root / O5_RUNS[0][1], scale=1)
        np.testing.assert_allclose(offsets, [-9, -6.8, 6.8, 9])

    def test_panel_scales_and_shoes(self):
        fig = plot_h_interval_panel(self.root)
        self.addCleanup(plt.close, fig)
        for ax, limit in zip(fig.axes, [10, 6], strict=True):
            np.testing.assert_allclose(ax.get_xlim(), [-limit, limit])
            self.assertTrue(ax.get_xticklabels())
            # Check the plotted SH0ES error bar and the corresponding shaded region.
            shoes = ax.containers[1]
            xs = shoes.lines[2][0].get_segments()[0][:, 0]
            expected = np.array([-1, 1]) * 100 * 1.04 / 73.04
            np.testing.assert_allclose(xs, expected)
            np.testing.assert_allclose(ax.patches[1].get_bbox().intervalx, expected)

        # The scaled CE 90% interval must fit inside the panel without clipping.
        ce = fig.axes[1]
        expected = 0.37 * 0.90 * 100 * np.sqrt(9000 / 300000)
        self.assertAlmostEqual(ce.dataLim.xmax, expected)
        self.assertLess(ce.dataLim.xmax, ce.get_xlim()[1])
