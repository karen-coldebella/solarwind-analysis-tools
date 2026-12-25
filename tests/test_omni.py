import cdflib
import numpy as np

from solarwind_tools.omni import fill_to_nan, read_omni


def test_fill_value_becomes_nan_and_real_data_stays():
    values = np.array([1.5, 9.999, 99999.9], dtype="float32")
    result = fill_to_nan(values, np.float32(99999.9))
    np.testing.assert_allclose(result, [1.5, 9.999, np.nan], rtol=1e-6)


def test_integer_variables_are_supported():
    np.testing.assert_array_equal(fill_to_nan(np.array([-120, 99999]), 99999), [-120, np.nan])


def test_read_omni(monkeypatch):
    epoch = cdflib.cdfepoch.compute_epoch([[2014, 12, 21, 0, 0, 0, 0], [2014, 12, 21, 0, 1, 0, 0]])

    class FakeCDF:
        def __init__(self, path):
            pass

        def varget(self, name):
            return np.asarray(epoch) if name == "Epoch" else np.array([-50, 99999])

        def varattsget(self, name):
            return {"FILLVAL": 99999}

    monkeypatch.setattr(cdflib, "CDF", FakeCDF)
    df = read_omni("file.cdf", {"symh": "SYM_H"})
    assert [str(t) for t in df.index] == ["2014-12-21 00:00:00", "2014-12-21 00:01:00"]
    np.testing.assert_array_equal(df["symh"], [-50, np.nan])
