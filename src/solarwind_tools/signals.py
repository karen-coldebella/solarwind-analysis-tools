"""Time-series processing: gaps, field-aligned coordinates and spectra.

Times are in seconds from an arbitrary origin unless stated otherwise.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import binary_dilation, median_filter

EARTH_RADIUS_KM = 6371.2


def finite_interp(t, x):
    """Fill NaN by linear interpolation along axis 0 (x: (N,) or (N, k)).

    Columns with fewer than two finite values become all NaN.
    """
    x = np.array(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() < 2:
            x[:, j] = np.nan
            continue
        x[:, j] = np.interp(t, t[ok], x[ok, j])
    return x.squeeze()


def uniform(t, x, dt):
    """Resample (t, x) to a uniform grid with step ``dt``, filling gaps."""
    grid = np.arange(t[0], t[-1], dt)
    if x.ndim == 1:
        return grid, np.interp(grid, t, finite_interp(t, x))
    columns = [np.interp(grid, t, finite_interp(t, x[:, j])) for j in range(x.shape[1])]
    return grid, np.column_stack(columns)


def running_mean(x, window):
    """Centred running mean along axis 0; ``window`` is a number of samples."""
    return pd.DataFrame(x).rolling(window, center=True, min_periods=1).mean().values


def break_at_gaps(t, x, max_gap_s):
    """Insert a NaN in every gap longer than ``max_gap_s``.

    Keeps matplotlib from drawing a line across the gap. ``t`` holds dates.
    """
    t = pd.DatetimeIndex(t)
    x = np.asarray(x, dtype=float)
    order = np.argsort(t.values)
    t, x = t[order], x[order]
    dt = np.diff(t.values).astype("timedelta64[ns]").astype(float) / 1e9
    idx = np.where(dt > max_gap_s)[0]
    if idx.size == 0:
        return t.values, x
    t_mid = t.values[idx] + (t.values[idx + 1] - t.values[idx]) // 2
    return np.insert(t.values, idx + 1, t_mid), np.insert(x, idx + 1, np.nan)


def mask_near_earth(t, x, t_pos, pos, r_min):
    """Set x to NaN where the spacecraft is closer than ``r_min`` Earth radii.

    ``t`` and ``t_pos`` hold dates; ``pos`` may be in km or in Earth radii.
    """
    r = np.linalg.norm(pos, axis=1)
    if np.nanmedian(r) > 100:
        r = r / EARTH_RADIUS_KM

    def nanoseconds(times):
        return pd.DatetimeIndex(times).values.astype("datetime64[ns]").astype("int64").astype(float)

    ok = np.isfinite(r)
    r_at_t = np.interp(nanoseconds(t), nanoseconds(t_pos)[ok], r[ok])
    x = np.array(x, dtype=float)
    x[r_at_t < r_min] = np.nan
    return x


def unit(v):
    """Normalise each row of an (N, 3) array."""
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fac_transform(t, B, R, background_s):
    """Fluctuations of B in field-aligned coordinates.

    ``t`` must be uniform; ``B`` and ``R`` are (N, 3) in the same system.
    The background field is a running mean over ``background_s`` seconds.

    Returns the parallel, azimuthal (eastward, b x r) and radial components,
    the unit background field and the background field.
    """
    dt = np.median(np.diff(t))
    B0 = running_mean(B, max(int(background_s / dt), 3))
    b_hat = unit(B0)
    e_phi = unit(np.cross(b_hat, R))
    e_rad = np.cross(e_phi, b_hat)
    dB = B - B0
    parallel, azimuthal, radial = (
        np.einsum("ij,ij->i", dB, e) for e in (b_hat, e_phi, e_rad)
    )
    return parallel, azimuthal, radial, b_hat, B0


def psd_spectrogram(t, x, window_s, step_s, fmin, fmax, max_gap_fraction=0.3):
    """Sliding-window power spectral density (Hann window, linear detrend).

    NaN are interpolated, and windows where more than ``max_gap_fraction`` of
    the samples were interpolated are set to NaN.

    Returns window-centre times (same origin as ``t``), frequencies within
    [fmin, fmax] and the PSD with shape (time, frequency).
    """
    dt = np.median(np.diff(t))
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        raise RuntimeError("psd_spectrogram: input is entirely NaN")
    filled = x if ok.all() else np.interp(t, t[ok], x[ok])

    nperseg = int(window_s / dt)
    step = max(int(step_s / dt), 1)
    f, centres, S = signal.spectrogram(
        filled, fs=1 / dt, window="hann", nperseg=nperseg,
        noverlap=nperseg - step, detrend="linear", scaling="density",
    )

    good = np.array([ok[i * step:i * step + nperseg].mean() for i in range(S.shape[-1])])
    S[:, good < 1 - max_gap_fraction] = np.nan

    band = (f >= fmin) & (f <= fmax)
    return t[0] + centres, f[band], S[band].T


def gyrofrequencies(B_nT, magnetic_latitude):
    """Gyrofrequencies in Hz from the local field and magnetic latitude (rad).

    Returns the equatorial electron gyrofrequency, mapped with a dipole field,
    and the local H+, He+ and O+ gyrofrequencies.
    """
    dipole = np.cos(magnetic_latitude) ** 6 / np.sqrt(1 + 3 * np.sin(magnetic_latitude) ** 2)
    f_ce_equator = 27.99 * (B_nT * dipole)
    f_H = 0.015232 * B_nT
    return f_ce_equator, f_H, f_H / 4.0, f_H / 16.0


def find_spectral_line(f, S, search, factor=3.0, base_window=21, pad=1):
    """Flag frequency bins with a persistent narrow line, as left by an instrument.

    The time-median spectrum is compared, in log scale, with a local floor given
    by a median filter over ``base_window`` bins. Bins inside ``search`` that
    exceed the floor by ``factor`` are flagged, plus ``pad`` neighbours.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(S, axis=0)
    log_median = np.log10(np.where(median > 0, median, np.nan))
    ok = np.isfinite(log_median)
    if ok.sum() <= 5:
        return np.zeros(f.size, dtype=bool)
    bins = np.arange(f.size)
    log_median = np.interp(bins, bins[ok], log_median[ok])
    excess = log_median - median_filter(log_median, size=base_window, mode="nearest")
    line = (f >= search[0]) & (f <= search[1]) & (excess > np.log10(factor))
    return binary_dilation(line, iterations=pad) if line.any() and pad else line


def interpolate_bins(f, S, bad):
    """Replace the ``bad`` frequency bins by interpolating log(PSD) over frequency."""
    S = S.copy()
    if not bad.any():
        return S
    good = ~bad
    with np.errstate(divide="ignore", invalid="ignore"):
        log_S = np.log10(S)
    for i in range(S.shape[0]):
        row = log_S[i, good]
        ok = np.isfinite(row)
        S[i, bad] = 10 ** np.interp(f[bad], f[good][ok], row[ok]) if ok.sum() >= 2 else np.nan
    return S
