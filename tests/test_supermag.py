import numpy as np
import pandas as pd
import pytest

from solarwind_tools import supermag

ANSWER = ('<b>Warning</b>: Undefined variable<br />\n'
          '[{"tval":1434844800.0,"SME":120.5,"SML":-80.2},'
          '{"tval":1434844860.0,"SME":999999.0,"SML":999999.0}]')


def test_parse_skips_server_warnings_and_masks_fill():
    df = supermag.parse_indices(ANSWER, ("SME", "SML"))
    assert df.index[0] == pd.Timestamp("2015-06-21")
    np.testing.assert_array_equal(df["SME"], [120.5, np.nan])
    np.testing.assert_array_equal(df["SML"], [-80.2, np.nan])


def test_answer_without_data_is_an_error():
    with pytest.raises(ValueError, match="no data"):
        supermag.parse_indices("ERROR: something", ("SME",))


def test_missing_user_is_reported_before_any_request():
    with pytest.raises(ValueError, match="local_paths.toml"):
        supermag.fetch_indices(None, pd.Timestamp("2015-06-21"), pd.Timestamp("2015-06-22"))


def test_one_request_per_day_and_invalid_user(monkeypatch):
    days = []

    class Response:
        text = ANSWER
        ok = True
        status_code = 200

    def get(url, params, timeout):
        days.append(params["start"])
        return Response()

    monkeypatch.setattr(supermag.requests, "get", get)
    period = pd.Timestamp("2015-06-21"), pd.Timestamp("2015-06-23")
    df = supermag.fetch_indices("user", *period)
    assert days == ["2015-06-21T00:00", "2015-06-22T00:00"]
    assert len(df) == 2

    Response.text = "400 Bad Request: Invalid user name"
    with pytest.raises(ValueError, match="user name"):
        supermag.fetch_indices("user", *period)

    Response.text, Response.ok, Response.status_code = "500 Internal Server Error", False, 500
    with pytest.raises(RuntimeError, match="error 500") as error:
        supermag.fetch_indices("my_user", *period)
    assert "my_user" not in str(error.value)
