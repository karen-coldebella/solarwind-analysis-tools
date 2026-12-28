"""Space weather events of a period, gathered from three independent sources.

* DONKI (NASA CCMC): CMEs, shocks, high speed streams, storms, radiation belt
  enhancements, magnetopause crossings, energetic particles and flares.
* Richardson & Cane: near-Earth ICMEs.
* OMNI hourly data: storms found from the Dst and Kp indices.

Every event is a dict with the keys in ``COLUMNS``; ``source`` says where it came
from and ``observed_at`` where its times were measured. Times are UT, without time
zone. DONKI shocks and streams are timed at L1, usually 30 to 80 min before the
same structure appears in OMNI, which is shifted to the Earth's bow shock.
"""

import html
import json
import re
import time
from io import StringIO

import pandas as pd
import requests

DONKI_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"
ICME_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
HAPI_URL = "https://cdaweb.gsfc.nasa.gov/hapi/data"

DONKI = "DONKI"
RICHARDSON_CANE = "Richardson & Cane"
OMNI = "OMNI"

DONKI_TYPES = ("CME", "IPS", "HSS", "GST", "RBE", "MPC", "SEP", "FLR")
DONKI_MAX_DAYS = 60  # the API refuses longer requests

# DataFrame column -> (variable in OMNI2_H0_MRG1HR, fill value).
# HAPI returns the variables in the order of the dataset, which is the one used here.
OMNI_HOURLY = {
    "B": ("ABS_B1800", 999.9),
    "Bz": ("BZ_GSM1800", 999.9),
    "density": ("N1800", 999.9),
    "speed": ("V1800", 9999.0),
    "Kp": ("KP1800", 99),
    "Dst": ("DST1800", 99999),
}

COLUMNS = [
    "start", "end", "type", "source", "observed_at", "details",
    "note", "event_id", "linked_events", "link",
]


def make_event(start, type_, source, observed_at, details="", **extra):
    event = dict.fromkeys(COLUMNS, "")
    event.update(start=start, end=pd.NaT, type=type_, source=source,
                 observed_at=observed_at, details=details, linked_events=[])
    event.update(extra)
    return event


def overlaps(event, start, stop):
    """True if the event touches the interval [start, stop)."""
    end = event["start"] if pd.isna(event["end"]) else event["end"]
    return event["start"] < stop and end >= start


# =============================================================================
# Download
# =============================================================================

def download(url, params, cache_file, max_age_days=30):
    """Return the text at ``url``, reusing ``cache_file`` while it is recent.

    The catalogues are revised after the events, so the cache expires.
    """
    if cache_file.is_file():
        age_days = (time.time() - cache_file.stat().st_mtime) / 86400
        if age_days < max_age_days:
            return cache_file.read_text(encoding="utf-8")

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(response.text, encoding="utf-8")
    return response.text


def split_period(start, stop, max_days=DONKI_MAX_DAYS):
    """Split [start, stop) into (first day, last day) pairs, both inclusive."""
    chunks = []
    while start < stop:
        chunk_stop = min(start + pd.Timedelta(days=max_days), stop)
        chunks.append((start, chunk_stop - pd.Timedelta(days=1)))
        start = chunk_stop
    return chunks


# =============================================================================
# DONKI
# =============================================================================

def ut(value):
    return pd.Timestamp(value).tz_localize(None) if value else pd.NaT


def donki_details(type_, record):
    """Summarise the quantities that matter for each kind of event."""
    if type_ == "CME":
        best = [a for a in record.get("cmeAnalyses") or [] if a.get("isMostAccurate")]
        if not best:
            return "no analysis"
        cme = best[0]
        return (f"speed {cme.get('speed')} km/s; half angle {cme.get('halfAngle')} deg; "
                f"lat/lon {cme.get('latitude')}/{cme.get('longitude')}")
    if type_ == "GST":
        kp = [k["kpIndex"] for k in record.get("allKpIndex") or []]
        return f"Kp max {max(kp)}" if kp else ""
    if type_ == "FLR":
        return f"class {record.get('classType')}"
    return ""


def parse_donki(type_, records, location="Earth"):
    """Convert DONKI records to events. Shocks seen elsewhere are left out."""
    events = {}
    for record in records or []:
        if type_ == "IPS" and record.get("location") != location:
            continue
        start = record.get("eventTime") or record.get("startTime") or record.get("beginTime")
        end = record.get("endTime")
        if type_ == "GST" and record.get("allKpIndex"):
            end = max(k["observedTime"] for k in record["allKpIndex"])
        instruments = ", ".join(i["displayName"] for i in record.get("instruments") or [])
        event_id = next(
            (record[k] for k in ("activityID", "gstID", "hssID", "rbeID", "mpcID", "sepID", "flrID")
             if record.get(k)), "")
        # keyed by id: neighbouring requests may return the same event
        events[event_id or (type_, start)] = make_event(
            ut(start), type_, DONKI, instruments or ("Earth" if type_ == "GST" else ""),
            donki_details(type_, record),
            end=ut(end),
            event_id=event_id,
            linked_events=[e["activityID"] for e in record.get("linkedEvents") or []],
            link=record.get("link") or "",
        )
    return list(events.values())


def fetch_donki(type_, start, stop, cache_dir, max_age_days=30):
    records = []
    for first, last in split_period(start, stop):
        params = {"startDate": f"{first:%Y-%m-%d}", "endDate": f"{last:%Y-%m-%d}"}
        cache = cache_dir / f"donki_{type_}_{first:%Y%m%d}_{last:%Y%m%d}.json"
        records += json.loads(
            download(f"{DONKI_URL}/{type_}", params, cache, max_age_days) or "[]") or []
    return parse_donki(type_, records)


def event_chains(events):
    """Follow the DONKI links from each cause to its later effects.

    Returns lists of events. A chain starts at a CME or, when no CME is linked, at
    the earliest shock or stream. Particle events and flares end a branch, because
    they are often linked to several unrelated CMEs.
    """
    by_id = {e["event_id"]: e for e in events if e["event_id"]}
    neighbours = {i: set() for i in by_id}
    for i, event in by_id.items():
        for j in event["linked_events"]:
            if j in by_id:
                neighbours[i].add(j)
                neighbours[j].add(i)

    def follow(root):
        found, pending = {root}, [root]
        while pending:
            i = pending.pop()
            if by_id[i]["type"] in ("SEP", "FLR"):
                continue
            for j in neighbours[i] - found:
                if by_id[j]["type"] != "CME" and by_id[j]["start"] >= by_id[i]["start"]:
                    found.add(j)
                    pending.append(j)
        return found

    ordered = sorted(by_id, key=lambda i: by_id[i]["start"])
    chains, covered = [], set()
    for types in (("CME",), ("IPS", "HSS")):
        for root in ordered:
            if by_id[root]["type"] in types and root not in covered:
                chain = follow(root)
                if len(chain) > 1:
                    chains.append(sorted((by_id[i] for i in chain), key=lambda e: e["start"]))
                    covered |= chain
    return sorted(chains, key=lambda c: c[0]["start"])


# =============================================================================
# Richardson & Cane
# =============================================================================

ICME_TIME = re.compile(r"^(\d{4}/\d{1,2}/\d{1,2}) (\d{2})(\d{2})\s*(?:\(?([AWS])\)?)?")
ICME_REFERENCE = {None: "Earth (SSC) or estimate", "A": "ACE", "W": "Wind", "S": "SOHO"}
MAGNETIC_CLOUD = {"0": "no magnetic cloud", "1": "field rotation, not a full magnetic cloud",
                  "2": "magnetic cloud"}


def icme_time(text):
    """Return (time, spacecraft letter), or None if the cell holds no full time."""
    match = ICME_TIME.match(text)
    if not match:
        return None
    day, hour, minute, spacecraft = match.groups()
    # timedelta instead of parsing, so that "2400" is accepted
    when = pd.Timestamp(day) + pd.Timedelta(hours=int(hour), minutes=int(minute))
    return when, spacecraft


def parse_icmes(page):
    """Read the ICME table. Returns (events, rows that could not be read)."""
    events, rejected = [], []
    for row in re.split(r"<tr[^>]*>", page, flags=re.I)[1:]:
        cells = [
            " ".join(html.unescape(re.sub(r"<[^>]+>", "", cell)).split())
            for cell in re.split(r"<td[^>]*>", row, flags=re.I)[1:]
        ]
        if not cells or not re.match(r"\d{4}/", cells[0]):
            continue
        times = [icme_time(cell) for cell in cells[:3]]
        if len(cells) < 18 or None in times:
            rejected.append(cells)
            continue
        (disturbance, spacecraft), (start, _), (end, _) = times
        cloud = MAGNETIC_CLOUD.get(cells[14][:1], "magnetic cloud unknown")
        note = f"LASCO CME {cells[17]}" if re.search(r"\d", cells[17]) else ""
        events.append(make_event(
            disturbance, "ICME", RICHARDSON_CANE, ICME_REFERENCE[spacecraft],
            f"ICME body {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}; "
            f"mean speed {cells[11]} km/s; B {cells[13]} nT; Dst {cells[15]} nT; {cloud}",
            end=end, note=note, link=ICME_URL,
        ))
    return events, rejected


def fetch_icmes(cache_dir, max_age_days=30):
    page = download(ICME_URL, None, cache_dir / "richardson_cane.html", max_age_days)
    events, rejected = parse_icmes(page)
    if not events:
        raise ValueError("no ICME found in the table; its format may have changed")
    return events, rejected


# =============================================================================
# OMNI
# =============================================================================

def parse_omni_hourly(text, start, stop):
    """Read the HAPI CSV. Kp is converted from Kp*10 (5- is 47) to 4.7.

    Hours of [start, stop) that OMNI does not have yet are filled with NaN.
    """
    # Without data in the interval, HAPI answers with an empty or JSON message
    if not re.match(r"\d{4}-", text):
        text = ""
    df = pd.read_csv(StringIO(text), header=None, names=["time", *OMNI_HOURLY])
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.tz_localize(None).dt.floor("h")
    df = df.set_index("time").astype(float)
    for column, (_, fill) in OMNI_HOURLY.items():
        df[column] = df[column].mask(df[column] >= fill * 0.999)
    df["Kp"] /= 10
    return df.reindex(pd.date_range(start, stop, freq="h", inclusive="left"))


def fetch_omni_hourly(start, stop, cache_dir, max_age_days=30):
    params = {
        "id": "OMNI2_H0_MRG1HR",
        "parameters": ",".join(name for name, _ in OMNI_HOURLY.values()),
        "time.min": f"{start:%Y-%m-%dT%H:%M:%SZ}",
        "time.max": f"{stop:%Y-%m-%dT%H:%M:%SZ}",
        "format": "csv",
    }
    cache = cache_dir / f"omni_hourly_{start:%Y%m%d}_{stop:%Y%m%d}.csv"
    return parse_omni_hourly(
        download(HAPI_URL, params, cache, max_age_days), start, stop)


def storm_class(dst):
    """Class from the minimum Dst (Gonzalez et al., 1994)."""
    if dst <= -100:
        return "intense"
    if dst <= -50:
        return "moderate"
    return "Kp only"


def find_storms(df, dst_max=-50, kp_min=4.7, max_gap_hours=12):
    """Find storms: hours with Dst <= dst_max or Kp >= kp_min.

    Active hours separated by up to ``max_gap_hours`` belong to the same storm;
    otherwise a slow recovery around the threshold would count as new storms.
    """
    active = df[(df["Dst"] <= dst_max) | (df["Kp"] >= kp_min)]
    if active.empty:
        return []
    new_storm = active.index.to_series().diff() > pd.Timedelta(hours=max_gap_hours)
    storms = []
    for _, hours in active.groupby(new_storm.cumsum()):
        start, end = hours.index[0], hours.index[-1] + pd.Timedelta(hours=1)
        dst, kp = hours["Dst"].min(), hours["Kp"].max()
        details = []
        if pd.notna(dst):
            details.append(f"Dst min {dst:.0f} nT ({storm_class(dst)}) "
                           f"at {hours['Dst'].idxmin():%Y-%m-%d %H}h")
        if pd.notna(kp):
            details.append(f"Kp max {kp:.1f}")
        storms.append(make_event(start, "GST", OMNI, "Earth", "; ".join(details), end=end))
    return storms


# =============================================================================
# Comparison between sources
# =============================================================================

def add_cross_checks(events, donki_ok=("GST", "IPS"), tolerance=pd.Timedelta(hours=3)):
    """Write in ``note`` whether DONKI has the storms and ICMEs of the other sources.

    ``donki_ok`` lists the DONKI types that were downloaded; a type that failed is
    not checked, since its absence would mean nothing.
    """
    def add(event, text):
        event["note"] = "; ".join(filter(None, [event["note"], text]))

    def donki(type_):
        return [e for e in events if e["source"] == DONKI and e["type"] == type_]

    for event in events:
        if event["source"] == OMNI and event["type"] == "GST" and "GST" in donki_ok:
            found = any(overlaps(s, event["start"] - tolerance, event["end"] + tolerance)
                        for s in donki("GST"))
            add(event, "also in DONKI" if found else "not in DONKI")
        if event["source"] == RICHARDSON_CANE and "IPS" in donki_ok:
            near = [s for s in donki("IPS") if abs(s["start"] - event["start"]) <= tolerance]
            if near:
                shock = min(near, key=lambda s: abs(s["start"] - event["start"]))
                add(event, f"DONKI shock at {shock['start']:%Y-%m-%d %H:%M}")
            else:
                add(event, "no DONKI shock nearby")


def to_table(events):
    """DataFrame in time order, with the linked ids joined in one cell."""
    rows = [{**e, "linked_events": " ".join(e["linked_events"])} for e in events]
    table = pd.DataFrame(rows, columns=COLUMNS)
    return table.sort_values("start", kind="stable", ignore_index=True)
