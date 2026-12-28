import json
import os
import time

import pandas as pd
import pytest

from solarwind_tools import events as ev


def donki_event(type_, start, links=(), end=pd.NaT):
    return ev.make_event(pd.Timestamp(start), type_, ev.DONKI, "", end=end,
                         event_id=f"{type_} {start}", linked_events=list(links))


def omni(dst, kp):
    index = pd.date_range("2015-07-23", periods=len(dst), freq="h")
    return pd.DataFrame({"Dst": dst, "Kp": kp}, index=index, dtype=float)


def test_long_period_is_split_without_gaps_or_overlap():
    start, stop = pd.Timestamp("2015-01-01"), pd.Timestamp("2015-05-15")
    chunks = ev.split_period(start, stop)
    day = pd.Timedelta(days=1)
    assert chunks[0][0] == start and chunks[-1][1] == stop - day
    assert all(b[0] == a[1] + day for a, b in zip(chunks, chunks[1:]))
    assert all((last - first).days < ev.DONKI_MAX_DAYS for first, last in chunks)


def test_donki_shocks_away_from_earth_are_left_out():
    records = [
        {"activityID": "a", "eventTime": "2015-06-22T17:59Z", "location": "Earth",
         "instruments": [{"displayName": "ACE: MAG"}], "linkedEvents": [{"activityID": "cme"}]},
        {"activityID": "b", "eventTime": "2015-06-22T18:00Z", "location": "STEREO A"},
    ]
    (shock,) = ev.parse_donki("IPS", records)
    assert shock["start"] == pd.Timestamp("2015-06-22 17:59")
    assert shock["observed_at"] == "ACE: MAG"
    assert shock["linked_events"] == ["cme"]


def test_donki_storm_takes_end_and_maximum_from_kp():
    record = {"gstID": "g", "startTime": "2015-06-22T18:00Z", "linkedEvents": None,
              "allKpIndex": [{"observedTime": "2015-06-22T21:00Z", "kpIndex": 8.0},
                             {"observedTime": "2015-06-23T15:00Z", "kpIndex": 6.0}]}
    (storm,) = ev.parse_donki("GST", [record])
    assert storm["end"] == pd.Timestamp("2015-06-23 15:00")
    assert storm["details"] == "Kp max 8.0"


def test_empty_donki_answer():
    assert ev.parse_donki("RBE", None) == []


def test_chains_do_not_mix_cmes_that_share_a_particle_event():
    events = [
        donki_event("CME", "2015-06-18", ["IPS 2015-06-21"]),
        donki_event("CME", "2015-06-20", ["IPS 2015-06-23", "SEP 2015-06-22"]),
        donki_event("IPS", "2015-06-21", ["SEP 2015-06-22"]),
        donki_event("SEP", "2015-06-22"),
        donki_event("IPS", "2015-06-23", ["GST 2015-06-24"]),
        donki_event("GST", "2015-06-24"),
        donki_event("CME", "2015-06-25"),
    ]
    chains = [[e["event_id"] for e in chain] for chain in ev.event_chains(events)]
    assert chains == [
        ["CME 2015-06-18", "IPS 2015-06-21", "SEP 2015-06-22"],
        ["CME 2015-06-20", "SEP 2015-06-22", "IPS 2015-06-23", "GST 2015-06-24"],
    ]


def test_chain_without_cme_starts_at_the_shock():
    events = [donki_event("IPS", "2015-07-04", ["HSS 2015-07-05"]),
              donki_event("HSS", "2015-07-05", ["IPS 2015-07-04"])]
    (chain,) = ev.event_chains(events)
    assert [e["type"] for e in chain] == ["IPS", "HSS"]


def icme_row(*times, dst="-198 P", cloud="2H", cme="&nbsp;"):
    cells = [*times, "...", "...", "...", "...", "Y", "...", "2", "190", "610", "740",
             "14", cloud, dst, "1040", cme]
    return '<tr align="center">' + "".join(f"<td>\n{c} </td>" for c in cells) + "</tr>"


def test_icme_table():
    page = "<table><tr><td><b>Disturbance</b></td></tr>" + "".join([
        icme_row("2015/06/22 1833", "2015/06/23 0200", "2015/06/24 1400",
                 cme='<a href="x">2015/06/21 0236</a> HD'),
        icme_row("1998/05/04 0215(A)", "1998/05/04 1000", "1998/05/07 2400"),
        icme_row("2024/09/04 1032", "2024/09/4 1400", "2024/09/06 0000"),
        icme_row("2016/01/01 0000", "...", "2016/01/02 0000"),
    ]) + "</table>"
    events, rejected = ev.parse_icmes(page)
    assert [e["start"] for e in events] == [
        pd.Timestamp("2015-06-22 18:33"), pd.Timestamp("1998-05-04 02:15"),
        pd.Timestamp("2024-09-04 10:32")]
    assert events[0]["note"] == "LASCO CME 2015/06/21 0236 HD"
    assert "Dst -198 P nT; magnetic cloud" in events[0]["details"]
    assert events[1]["observed_at"] == "ACE"
    assert events[1]["end"] == pd.Timestamp("1998-05-08")
    assert events[1]["note"] == ""
    assert len(rejected) == 1


def test_omni_fill_values_and_kp_scale():
    text = ("2015-07-23T07:30:00.000Z,10.5,-9.7,5.9,433,53,-71\n"
            "2015-07-23T08:30:00.000Z,999.9,999.9,999.9,9999,99,99999\n")
    df = ev.parse_omni_hourly(
        text, pd.Timestamp("2015-07-23 07:00"), pd.Timestamp("2015-07-23 10:00"))
    assert df.index[0] == pd.Timestamp("2015-07-23 07:00")
    assert df["Kp"].iloc[0] == pytest.approx(5.3)
    assert df["Dst"].iloc[0] == -71
    assert len(df) == 3  # the hour OMNI did not return counts as missing
    assert df.iloc[1:].isna().all(axis=None)


@pytest.mark.parametrize("text", ["", '{"status": {"code": 1201}}', "<html></html>"])
def test_omni_without_data_in_the_period(text):
    df = ev.parse_omni_hourly(text, pd.Timestamp("2026-12-20"), pd.Timestamp("2026-12-21"))
    assert len(df) == 24 and df.isna().all(axis=None)
    assert ev.find_storms(df) == []


def test_storm_thresholds_are_inclusive():
    (storm,) = ev.find_storms(omni([-10, -50, -72, -40], [1, 1, 1, 1]))
    assert storm["start"] == pd.Timestamp("2015-07-23 01:00")
    assert storm["end"] == pd.Timestamp("2015-07-23 03:00")
    assert "Dst min -72 nT (moderate) at 2015-07-23 02h" in storm["details"]
    assert len(ev.find_storms(omni([0], [4.7]))) == 1
    assert ev.find_storms(omni([-49, None], [4.3, None])) == []


def test_slow_recovery_is_not_a_new_storm():
    dst = [-80] + [-45] * 8 + [-51]
    assert len(ev.find_storms(omni(dst, [1] * 10))) == 1
    assert len(ev.find_storms(omni([-80] + [-20] * 20 + [-80], [1] * 22))) == 2


def test_cross_checks():
    (storm,) = ev.find_storms(omni([-72], [5]))
    ev.add_cross_checks([storm], donki_ok=[])
    assert storm["note"] == ""  # DONKI unavailable: nothing can be said
    ev.add_cross_checks([storm], donki_ok=["GST"])
    assert storm["note"] == "not in DONKI"

    icme = ev.make_event(pd.Timestamp("2015-06-22 18:33"), "ICME", ev.RICHARDSON_CANE, "Earth")
    ev.add_cross_checks([icme, donki_event("IPS", "2015-06-22 17:59")])
    assert icme["note"] == "DONKI shock at 2015-06-22 17:59"


def test_overlap_includes_events_that_started_before():
    start, stop = pd.Timestamp("2015-07-20"), pd.Timestamp("2015-07-27")
    assert ev.overlaps(donki_event("GST", "2015-07-19", end=start), start, stop)
    assert not ev.overlaps(donki_event("HSS", "2015-07-19"), start, stop)
    assert not ev.overlaps(donki_event("HSS", "2015-07-27"), start, stop)


def test_cache_is_reused_until_it_expires(tmp_path, monkeypatch):
    calls = []

    class Response:
        text = json.dumps([])

        def raise_for_status(self):
            pass

    monkeypatch.setattr(ev.requests, "get", lambda *a, **k: calls.append(a) or Response())
    cache = tmp_path / "new" / "file.json"
    for _ in range(2):
        assert ev.download("url", None, cache) == "[]"
    assert len(calls) == 1

    old = time.time() - 31 * 86400
    os.utime(cache, (old, old))
    ev.download("url", None, cache)
    assert len(calls) == 2


def test_table_is_sorted_and_keeps_the_source():
    table = ev.to_table([donki_event("GST", "2015-06-23", ["a", "b"]),
                         donki_event("IPS", "2015-06-22")])
    assert list(table["type"]) == ["IPS", "GST"]
    assert set(table["source"]) == {ev.DONKI}
    assert table["linked_events"].iloc[1] == "a b"
