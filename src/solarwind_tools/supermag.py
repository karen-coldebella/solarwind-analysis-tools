"""Download of the SuperMAG auroral electrojet indices (1 min).

SME, SMU and SML are the SuperMAG versions of AE, AU and AL, computed from many
more stations (Newell & Gjerloev, 2011, doi:10.1029/2011JA016779). The service
requires a free account: https://supermag.jhuapl.edu/
"""

import json

import pandas as pd
import requests

SUPERMAG_URL = "https://supermag.jhuapl.edu/services/indices.php"
FILL_MIN = 999998  # SuperMAG marks missing values with 999999


def parse_indices(text, indices):
    """Read the JSON answer into a DataFrame indexed by time (UT)."""
    # The server may write PHP warnings before the JSON
    begin = text.find("[{")
    if begin < 0:
        raise ValueError(f"SuperMAG returned no data: {text.strip()[-200:]!r}")
    records, _ = json.JSONDecoder().raw_decode(text[begin:])
    df = pd.DataFrame(records)
    df.index = pd.to_datetime(df["tval"].astype(float), unit="s").rename("time")
    df = df[list(indices)].astype(float)
    return df.mask(df >= FILL_MIN)


def fetch_indices(user, start, stop, indices=("SME", "SML")):
    """Download ``indices`` for [start, stop), one day per request."""
    if not user:
        raise ValueError(
            "SuperMAG user name not set. Register at https://supermag.jhuapl.edu/ and "
            "add supermag_user = \"<user>\" to local_paths.toml, or set the "
            "SUPERMAG_USER environment variable."
        )
    frames = []
    for day in pd.date_range(start, stop, freq="D", inclusive="left"):
        response = requests.get(SUPERMAG_URL, timeout=120, params={
            "python": "",
            "nohead": "",
            "logon": user,
            "start": f"{day:%Y-%m-%dT%H:%M}",
            "extent": 86400,
            "indices": ",".join(indices).lower(),
        })
        if "Invalid user name" in response.text:
            raise ValueError("SuperMAG did not accept the user name; check supermag_user.")
        if not response.ok:
            # raise_for_status would show the user name, which is part of the URL
            raise RuntimeError(
                f"SuperMAG answered with error {response.status_code} for {day:%Y-%m-%d}: "
                f"{response.text.strip()[-100:]!r}. If it is a 5xx error, the problem is "
                "in their server; try again later."
            )
        frames.append(parse_indices(response.text, indices))
    df = pd.concat(frames)
    df = df[~df.index.duplicated()]
    return df[(df.index >= start) & (df.index < stop)]
