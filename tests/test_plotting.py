import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from solarwind_tools import plotting


def test_percentiles_ignore_invalid_and_non_positive_values():
    low, high = plotting.positive_percentiles(np.array([np.nan, -1, 0, 1, 10]), 0, 100)
    assert (low, high) == (1, 10)


def test_mlt_is_interpolated_across_midnight():
    assert plotting.interpolate_mlt(0.5, [0, 1], [23, 1]) % 24 == pytest.approx(0, abs=1e-9)
    assert plotting.interpolate_mlt(0.25, [0, 1], [23, 1]) == pytest.approx(23.5)


def test_figure_with_all_the_elements_can_be_drawn():
    t = np.datetime64("2013-10-02T00:00", "ns") + np.arange(10) * np.timedelta64(1, "h")
    y = np.array([1.0, 10, 100])
    fig, axes = plt.subplots(2, 2)
    for ax, cax in axes:
        plotting.spectrogram_panel(ax, cax, t, y, np.ones((10, 3)), "PSD", font_size=12,
                                   log_y=True, limits=(0.1, 10))
    panels = list(axes[:, 0])
    plotting.finish_panels(panels, "ab", t[0], t[-1], label_x=-0.1)
    plotting.add_position_axis(panels[-1], t, np.linspace(2, 6, 10), np.full(10, 5.0),
                               "VAP-B", font_size=12, label_x=-0.1)
    fig.canvas.draw()
    labels = [tick.get_text() for tick in panels[-1].get_xticklabels()]
    assert "00:00\n2.0\n5.0" in labels
    plt.close(fig)
