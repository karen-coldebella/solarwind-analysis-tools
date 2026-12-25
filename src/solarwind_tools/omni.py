"""Reading of OMNI high-resolution CDF files."""

import cdflib
import numpy as np
import pandas as pd

# DataFrame column -> variable name in the CDF file
OMNI_VARIABLES = {
    "SYMH_index": "SYM_H",
    "AE_index": "AE_INDEX",
    "flow_speed": "flow_speed",
    "proton_density": "proton_density",
    "temperature": "T",
    "Bx": "BX_GSE",
    "By": "BY_GSE",
    "Bz": "BZ_GSE",
    "Btotal": "F",
    "beta_plasma": "Beta",
    "alpha_ratio": "NaNp_Ratio",
}


def fill_to_nan(values, fill_value):
    """Return ``values`` as float, with the CDF fill value replaced by NaN."""
    values = np.asarray(values)
    is_fill = np.isclose(values.astype(float), float(fill_value), rtol=1e-6, atol=0)
    return np.where(is_fill, np.nan, values)


def read_omni(path, variables=OMNI_VARIABLES):
    """Read an OMNI CDF file into a DataFrame indexed by time (UT)."""
    cdf = cdflib.CDF(path)
    time = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")))
    columns = {
        column: fill_to_nan(cdf.varget(name), cdf.varattsget(name)["FILLVAL"])
        for column, name in variables.items()
    }
    return pd.DataFrame(columns, index=time)
