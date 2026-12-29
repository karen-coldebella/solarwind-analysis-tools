"""Downloaded time series kept on disk, one CSV file per source and period.

The first line of each file records when it was downloaded. Data of a period that
had ended long before the download are final and are reused for ever; those of a
recent period are still being completed, so they are downloaded again after a day.
"""

import pandas as pd
import requests

FINAL_AFTER = pd.Timedelta(days=60)
RECENT_MAX_AGE = pd.Timedelta(days=1)
STAMP = "# downloaded "


def read_cache(path):
    """Return (data, download time), or (None, None) if there is no file."""
    if not path.is_file():
        return None, None
    with path.open(encoding="utf-8") as file:
        downloaded = pd.Timestamp(file.readline().removeprefix(STAMP).strip())
        data = pd.read_csv(file, index_col="time", parse_dates=["time"])
    return data, downloaded


def write_cache(path, data, downloaded):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written aside first: an interruption must not leave half a file
    partial = path.with_name(path.name + ".part")
    with partial.open("w", encoding="utf-8", newline="") as file:
        file.write(f"{STAMP}{downloaded:%Y-%m-%dT%H:%M:%S}\n")
        data.to_csv(file, index_label="time", lineterminator="\n")
    partial.replace(path)


def cached_columns(path, columns, stop, download, refresh=False, now=None):
    """Return ``columns`` from ``path``, downloading only what is missing.

    ``download(columns)`` returns a DataFrame indexed by time (UT), and ``stop`` is
    the end of the period. If the download fails, older saved data are used.
    """
    columns = list(columns)
    now = now or pd.Timestamp.now("UTC").tz_localize(None)
    saved, downloaded = read_cache(path)
    known = [] if saved is None else list(saved.columns)
    missing = [c for c in columns if c not in known]

    final = saved is not None and downloaded - stop >= FINAL_AFTER
    fresh = final or (saved is not None and now - downloaded < RECENT_MAX_AGE)
    if fresh and not missing and not refresh:
        print(f"Reusing {path}")
        return saved[columns]

    # The file has a single date, so only final data can be mixed with new ones
    extend = final and not refresh
    wanted = missing if extend else known + missing
    try:
        data = download(wanted)
    except (requests.RequestException, RuntimeError, ValueError) as error:
        if missing:
            raise
        # Only the kind of error: its text may hold the SuperMAG user name
        print(f"WARNING: download failed ({type(error).__name__}); "
              f"using the data saved on {downloaded:%Y-%m-%d}: {path}")
        return saved[columns]

    if data.empty:
        return data[columns] if not extend else saved.join(data)[columns]
    if extend:
        data = saved.join(data, how="outer")
    write_cache(path, data, now)
    print(f"Saved in {path}")
    return data[columns]
