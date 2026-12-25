"""Plot elements shared by the multi-panel figures."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.colors import LogNorm


def set_font_size(size):
    """Scale all the figure text from one base size."""
    plt.rcParams.update({
        "font.size": size,
        "axes.labelsize": size,
        "xtick.labelsize": size - 2,
        "ytick.labelsize": size - 2,
        "legend.fontsize": size - 3,
        "figure.titlesize": size + 2,
    })


def positive_percentiles(Z, low=2, high=99):
    """Colour limits for a log scale: percentiles of the positive values."""
    z = Z[np.isfinite(Z) & (Z > 0)]
    return np.percentile(z, low), np.percentile(z, high)


def spectrogram_panel(ax, cax, t, y, Z, label, *, font_size, ylabel=None, log_y=False,
                      limits=None, norm=None, extend="neither", label_offset=42):
    """Draw Z, with shape (time, y), and its colorbar.

    ``limits`` sets a log colour scale (None: from percentiles) unless ``norm``
    is given. ``label_offset`` is the distance in points from the colorbar to
    its label.
    """
    if norm is None:
        norm = LogNorm(*(limits if limits is not None else positive_percentiles(Z)))
    im = ax.pcolormesh(t, y, Z.T, norm=norm, cmap="jet", shading="nearest", rasterized=True)
    cb = plt.colorbar(im, cax=cax, extend=extend)
    cb.set_label(label, fontsize=font_size - 2, rotation=270, va="bottom")
    cb.ax.tick_params(labelsize=font_size - 3)
    offset = mtransforms.ScaledTranslation(label_offset / 72, 0, cb.ax.figure.dpi_scale_trans)
    cb.ax.yaxis.set_label_coords(1.0, 0.5, transform=cb.ax.transAxes + offset)
    if log_y:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)


def interpolate_mlt(x, t, mlt):
    """Interpolate magnetic local time (hours) across the 24 h -> 0 h step."""
    angle = np.unwrap(np.asarray(mlt) * np.pi / 12)
    return (np.interp(x, t, angle) * 12 / np.pi) % 24


def add_position_axis(ax, t, L_star, mlt, title, *, font_size, label_x):
    """Label the time axis with UT, L* and MLT."""
    ok = np.isfinite(L_star) & np.isfinite(mlt) & (L_star > 0)
    t, L_star, mlt = mdates.date2num(t)[ok], L_star[ok], mlt[ok]

    def tick_label(x, pos=None):
        return (f"{mdates.num2date(x).strftime('%H:%M')}\n"
                f"{np.interp(x, t, L_star):.1f}\n{interpolate_mlt(x, t, mlt):.1f}")

    size = font_size - 2
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(tick_label))
    ax.tick_params(axis="x", labelsize=size)
    for i, name in enumerate(("UT", "L*", "MLT")):
        ax.annotate(name, xy=(label_x, 0), xycoords="axes fraction",
                    xytext=(0, -(7 + i * 1.25 * size)), textcoords="offset points",
                    ha="right", va="top", fontsize=size)
    ax.set_xlabel(title, labelpad=8 * font_size / 9 + 22)


def finish_panels(axes, letters, start, stop, label_x):
    """Letter the panels, align their y labels and share the time limits."""
    for ax, letter in zip(axes, letters):
        ax.text(0.01, 0.92, f"({letter})", transform=ax.transAxes, fontweight="bold",
                va="top", bbox=dict(fc="w", alpha=.7, ec="none"))
        ax.set_xlim(np.datetime64(start), np.datetime64(stop))
        ax.yaxis.set_label_coords(label_x, 0.5)
    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
