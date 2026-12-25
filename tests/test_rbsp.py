import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from solarwind_tools import rbsp
from solarwind_tools.rbsp import RbspEvent, fill_missing_component

OK = {"http": {"status_code": 200}}


class FakeClient:
    """Answers each request with the next item: a Dataset, None or an exception."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def get_data(self, dataset, variables, start, stop, **kwargs):
        self.requests.append((dataset, variables, start, stop))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return (OK if answer is not None else {"http": {"status_code": 503}}), answer


def event(*answers, start="2013-10-02T10:00:00Z", stop="2013-10-03T04:00:00Z"):
    return RbspEvent("b", start, stop, client=FakeClient(*answers))


@pytest.fixture
def waits(monkeypatch):
    waits = []
    monkeypatch.setattr(rbsp.time, "sleep", waits.append)
    return waits


def test_fetch_retries_with_growing_waits(waits):
    data = xr.Dataset()
    e = event(requests.exceptions.ConnectionError("dropped"), None, data)
    assert e.fetch("density", ["density"]) is data
    assert waits == [5, 10]
    assert e.client.requests[0] == (
        "RBSP-B_DENSITY_EMFISIS-L4", ["density"], "2013-10-02T10:00:00Z", "2013-10-03T04:00:00Z")


def test_fetch_gives_up(waits):
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        event(None, None).fetch("density", ["density"], retries=2)


def test_missing_component_makes_e_perpendicular_to_b():
    b = np.array([[0.6, 0, 0.8], [0.1, 0, 0.995]])
    E = np.array([[np.nan, 2, 3], [np.nan, 2, 3.0]])
    rebuilt = fill_missing_component(E, b)
    assert rebuilt[0] @ b[0] == pytest.approx(0)
    assert np.isnan(rebuilt[1, 0])  # B is almost perpendicular to x
    assert np.isnan(E[:, 0]).all()  # the input is unchanged
    with pytest.raises(RuntimeError):
        fill_missing_component(np.full((2, 3), np.nan), b)


def flux_dataset(name, dims, energy):
    """Flux equal to 100 * channel + pitch angle index, with shape given by dims."""
    sizes = {"Epoch": 4, "FEDU_Energy": 3, "FEDU_Alpha": 2}
    channel, angle = np.meshgrid(range(3), range(2), indexing="ij")
    flux = xr.DataArray(
        np.broadcast_to(100.0 * channel + angle + 1, (4, 3, 2)).copy(),
        dims=("Epoch", "FEDU_Energy", "FEDU_Alpha"),
        coords={"Epoch": pd.date_range("2013-10-02", periods=sizes["Epoch"], freq="1min"),
                "FEDU_Energy": energy, "FEDU_Alpha": [30.0, 90.0]})
    flux[0, 1, 0], flux[1, 1, 0] = -1e31, 0
    return xr.Dataset({name: flux.transpose(*dims)})


@pytest.mark.parametrize("instrument, name, dims, energy", [
    ("rept", "FEDU", ("Epoch", "FEDU_Energy", "FEDU_Alpha"), [1.0, 2.0, 3.0]),
    ("mageis", "FEDU_byA_atE", ("Epoch", "FEDU_Alpha", "FEDU_Energy"), [-1e31, 2000.0, 3000.0]),
])
def test_pitch_angle_distribution(instrument, name, dims, energy):
    e = event(flux_dataset(name, dims, energy))
    t, alpha, flux, used = e.pitch_angle_distribution(instrument, 2.1)
    assert used == pytest.approx(2.0)
    assert t.size == 4 and list(alpha) == [30, 90]
    np.testing.assert_array_equal(flux[:, 0], [np.nan, np.nan, 101, 101])
    np.testing.assert_array_equal(flux[:, 1], [102] * 4)


def test_chunks_cover_the_event_without_overlap():
    e = event()
    assert [str(a) for a, _ in e._chunks(None)] == ["2013-10-02 10:00:00", "2013-10-03 00:00:00"]
    chunks = e._chunks(4)
    assert chunks[0][0] == e.start and chunks[-1][1] == e.stop
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))


def test_emic_spectrogram_finds_a_wave_across_chunks():
    start, stop = "2013-10-02T23:50:00Z", "2013-10-03T00:10:00Z"

    def field(a, b, step):
        t = pd.date_range(a, b, freq=step)
        s = (t - pd.Timestamp("2013-10-02")).total_seconds().values
        B = np.column_stack([np.zeros((s.size, 2)), 200 + np.sin(2 * np.pi * s)])
        return xr.Dataset({"Mag": (("Epoch", "axis"), B),
                           "coordinates": (("Epoch", "axis"), np.tile([3e4, 0, 0], (s.size, 1)))},
                          coords={"Epoch": t})

    mag = field("2013-10-02T23:50", "2013-10-03T00:10", "1s")
    hires = [field(a, b, "15625us") for a, b in (("2013-10-02T23:48", "2013-10-03T00:02"),
                                                 ("2013-10-02T23:58", "2013-10-03T00:12"))]
    e = event(*hires, start=start, stop=stop)
    t, f, S = e.emic_spectrogram(mag, (0.3, 6), 30, 15, 120, chunk_hours=None)
    assert (np.diff(t) > np.timedelta64(0)).all()
    assert t[0] >= np.datetime64(e.start) and t[-1] < np.datetime64(e.stop)
    assert f[np.median(S, axis=0).argmax()] == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError):
        e.emic_spectrogram(mag, (0.3, 6), 30, 15, 120, quantity="wrong")
