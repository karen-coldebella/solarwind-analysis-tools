import numpy as np
import pytest

from solarwind_tools import signals


def test_uniform_fills_gaps_in_one_and_several_columns():
    t = np.array([0.0, 1.0, 2.0, 4.0])
    x = np.array([0.0, np.nan, 2.0, 4.0])
    grid, y = signals.uniform(t, x, 1.0)
    np.testing.assert_allclose(grid, [0, 1, 2, 3])
    np.testing.assert_allclose(y, grid)
    _, columns = signals.uniform(t, np.column_stack([x, 2 * x]), 1.0)
    np.testing.assert_allclose(columns, np.column_stack([grid, 2 * grid]))


def test_uniform_keeps_an_empty_column_as_nan():
    t = np.arange(5.0)
    _, y = signals.uniform(t, np.column_stack([t, np.full(5, np.nan)]), 1.0)
    assert np.isfinite(y[:, 0]).all() and np.isnan(y[:, 1]).all()


def test_break_at_gaps_inserts_one_nan_inside_the_gap():
    t = np.datetime64("2013-10-02T00:00:00", "ns") + np.array([0, 60, 1260]) * np.timedelta64(1, "s")
    t_out, x_out = signals.break_at_gaps(t, [1.0, 2.0, 3.0], max_gap_s=600)
    assert t_out[1] < t_out[2] < t_out[3]
    np.testing.assert_array_equal(x_out, [1, 2, np.nan, 3])


@pytest.mark.parametrize("unit_length", [1.0, signals.EARTH_RADIUS_KM])
def test_mask_near_earth_accepts_km_and_earth_radii(unit_length):
    t = np.datetime64("2013-10-02", "ns") + np.arange(3) * np.timedelta64(60, "s")
    pos = np.array([[1.5, 0, 0], [3, 0, 0], [5, 0, 0]]) * unit_length
    x = signals.mask_near_earth(t, [1.0, 2.0, 3.0], t, pos, r_min=2)
    np.testing.assert_array_equal(x, [np.nan, 2, 3])


def test_fac_transform_separates_the_components():
    """Background along z and spacecraft on x: azimuthal is y, radial is x."""
    t = np.arange(4000.0)
    waves = np.column_stack([a * np.sin(2 * np.pi * t / 50) for a in (1, 2, 3)])
    R = np.tile([5.0, 0, 0], (t.size, 1))
    parallel, azimuthal, radial, b_hat, _ = signals.fac_transform(
        t, waves + [0, 0, 1e6], R, background_s=1000)
    middle = slice(1000, 3000)
    np.testing.assert_allclose(b_hat[middle], np.tile([0, 0, 1], (2000, 1)), atol=1e-5)
    np.testing.assert_allclose(parallel[middle], waves[middle, 2], atol=0.02)
    np.testing.assert_allclose(azimuthal[middle], waves[middle, 1], atol=0.02)
    np.testing.assert_allclose(radial[middle], waves[middle, 0], atol=0.02)


def test_psd_has_the_wave_frequency_and_power():
    t = np.arange(0, 20000, 10.0)
    _, f, S = signals.psd_spectrogram(t, 3 * np.sin(2 * np.pi * 0.01 * t), 2000, 500, 0.001, 0.03)
    assert f[S[0].argmax()] == pytest.approx(0.01)
    # a sine of amplitude A has variance A^2 / 2
    np.testing.assert_allclose(S.sum(axis=1) * (f[1] - f[0]), 4.5, rtol=0.02)


def test_psd_masks_only_windows_that_were_mostly_gap():
    t = np.arange(1000.0)
    x = np.sin(t)
    x[400:500] = np.nan
    centres, _, S = signals.psd_spectrogram(t, x, 100, 50, 0, 0.5)
    empty = np.isnan(S).all(axis=1)
    np.testing.assert_allclose(centres[empty], [400, 450, 500])


def test_psd_rejects_empty_input():
    with pytest.raises(RuntimeError, match="NaN"):
        signals.psd_spectrogram(np.arange(100.0), np.full(100, np.nan), 10, 5, 0, 1)


def test_gyrofrequencies():
    electron, hydrogen, helium, oxygen = signals.gyrofrequencies(np.array([100.0]), np.array([0.0]))
    assert electron[0] == pytest.approx(2799)
    assert hydrogen[0] == pytest.approx(1.5232)
    assert hydrogen[0] / helium[0] == 4 and hydrogen[0] / oxygen[0] == 16
    # away from the equator the local field is stronger than the equatorial one
    assert signals.gyrofrequencies(100.0, np.radians(20))[0] < electron[0]


def test_instrument_line_is_found_and_removed():
    f = np.linspace(0.05, 3, 90)
    clean = np.tile(1 / f ** 2, (20, 1))
    S = clean.copy()
    k = int(np.argmin(np.abs(f - 1.5)))
    S[:, k] *= 50
    bad = signals.find_spectral_line(f, S, search=(1, 2))
    np.testing.assert_array_equal(np.where(bad)[0], [k - 1, k, k + 1])
    np.testing.assert_allclose(signals.interpolate_bins(f, S, bad), clean, rtol=0.01)
    assert not signals.find_spectral_line(f, S, search=(2, 3)).any()
    assert not signals.find_spectral_line(f, clean, search=(1, 2)).any()
