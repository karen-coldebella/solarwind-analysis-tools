import pandas as pd
import pytest

from solarwind_tools.cache import cached_columns

STOP = pd.Timestamp("2015-06-22")
LATER = pd.Timestamp("2026-01-01")


class Source:
    def __init__(self):
        self.requests, self.fail = [], False

    def __call__(self, columns):
        self.requests.append(columns)
        if self.fail:
            raise RuntimeError("offline")
        index = pd.date_range("2015-06-21", periods=2, freq="min", name="time")
        return pd.DataFrame({c: [1.5, float("nan")] for c in columns}, index=index)


@pytest.fixture
def source():
    return Source()


def test_final_data_are_downloaded_once(tmp_path, source):
    path = tmp_path / "new" / "a.csv"
    first = cached_columns(path, ["x"], STOP, source, now=LATER)
    again = cached_columns(path, ["x"], STOP, source, now=LATER + pd.Timedelta(days=900))
    assert source.requests == [["x"]]
    pd.testing.assert_frame_equal(first, again, check_freq=False, check_index_type=False)


def test_only_missing_columns_are_downloaded(tmp_path, source):
    path = tmp_path / "a.csv"
    cached_columns(path, ["x"], STOP, source, now=LATER)
    both = cached_columns(path, ["y", "x"], STOP, source, now=LATER)
    assert source.requests == [["x"], ["y"]]
    assert list(both) == ["y", "x"] and len(both) == 2


def test_recent_data_expire_but_serve_when_offline(tmp_path, source, capsys):
    path, now = tmp_path / "a.csv", STOP + pd.Timedelta(days=2)
    cached_columns(path, ["x"], STOP, source, now=now)
    cached_columns(path, ["x"], STOP, source, now=now + pd.Timedelta(hours=5))
    assert len(source.requests) == 1
    source.fail = True
    df = cached_columns(path, ["x"], STOP, source, now=now + pd.Timedelta(days=3))
    assert len(source.requests) == 2 and len(df) == 2
    assert "WARNING" in capsys.readouterr().out


def test_refresh_downloads_again(tmp_path, source):
    path = tmp_path / "a.csv"
    cached_columns(path, ["x"], STOP, source, now=LATER)
    cached_columns(path, ["x"], STOP, source, now=LATER, refresh=True)
    assert len(source.requests) == 2


def test_failure_without_saved_data_is_raised(tmp_path, source):
    source.fail = True
    with pytest.raises(RuntimeError):
        cached_columns(tmp_path / "a.csv", ["x"], STOP, source, now=LATER)
    assert not list(tmp_path.iterdir())
