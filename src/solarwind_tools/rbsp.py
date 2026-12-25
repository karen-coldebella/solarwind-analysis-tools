"""Van Allen Probes (RBSP) data from NASA CDAWeb."""

import os
import tempfile
import time

import cdflib
import numpy as np
import pandas as pd
import requests
from cdasws import CdasWs
from cdasws.datarepresentation import DataRepresentation

from solarwind_tools.signals import (
    fac_transform, psd_spectrogram, running_mean, uniform, unit,
)

HTTP_TIMEOUT_S = 600
WFR_B = ["BuBu", "BvBv", "BwBw"]
WFR_FREQ = "WFR_frequencies"
E_FIELD = "efield_in_inertial_frame_spinfit_edotb_mgse"
ELECTRON_FLUX = {"rept": "FEDU", "mageis": "FEDU_byA_atE"}


def values(ds, var):
    """Variable as a float array, with CDF fill values (|x| > 1e30) as NaN."""
    a = np.asarray(ds[var].values, dtype=float)
    a[np.abs(a) > 1e30] = np.nan
    return a


def times(ds, var):
    """Time axis of a variable, as a DatetimeIndex."""
    return pd.DatetimeIndex(ds[var].coords[ds[var].dims[0]].values)


def fill_missing_component(E, b_hat, min_b=0.2):
    """Rebuild an all-NaN column of E from E . B = 0.

    Values are NaN where the matching component of ``b_hat`` is below ``min_b``.
    """
    missing = np.where(~np.isfinite(E).any(axis=0))[0]
    if missing.size == 0:
        return E
    if missing.size > 1:
        raise RuntimeError(f"E-field columns {missing} are entirely NaN")
    k = missing[0]
    others = [i for i in range(3) if i != k]
    with np.errstate(divide="ignore", invalid="ignore"):
        rebuilt = -(E[:, others] * b_hat[:, others]).sum(axis=1) / b_hat[:, k]
    rebuilt[np.abs(b_hat[:, k]) < min_b] = np.nan
    E = E.copy()
    E[:, k] = rebuilt
    return E


class RbspEvent:
    """Data of one probe ("a" or "b") during one time interval (UT)."""

    def __init__(self, probe, start, stop, client=None):
        self.probe = probe.upper()
        self.start = pd.Timestamp(start).tz_localize(None)
        self.stop = pd.Timestamp(stop).tz_localize(None)
        self.client = client or CdasWs(timeout=HTTP_TIMEOUT_S)
        p = self.probe
        self.datasets = dict(
            omni="OMNI_HRO_1MIN",
            density=f"RBSP-{p}_DENSITY_EMFISIS-L4",
            mag_gse=f"RBSP-{p}_MAGNETOMETER_1SEC-GSE_EMFISIS-L3",
            mag_sm=f"RBSP-{p}_MAGNETOMETER_1SEC-SM_EMFISIS-L3",
            mag_hires=f"RBSP-{p}_MAGNETOMETER_HIRES-GSE_EMFISIS-L3",
            wfr=f"RBSP-{p}_WFR-SPECTRAL-MATRIX-DIAGONAL_EMFISIS-L2",
            wna=f"RBSP-{p}_WNA-SURVEY_EMFISIS-L4",
            efw=f"RBSP{p}_EFW-L3",
            rept=f"RBSP{p}_REL03_ECT-REPT-SCI-L3",
            mageis=f"RBSP{p}_REL04_ECT-MAGEIS-L3",
        )

    # ------------------------------------------------------------ access
    def fetch(self, dataset, variables, start=None, stop=None, retries=6, wait_s=5):
        """Download variables as an xarray.Dataset.

        Failed requests are repeated, doubling the wait each time.
        """
        ds_id = self.datasets[dataset]
        interval = [
            pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")
            for t in (start or self.start, stop or self.stop)
        ]
        error = None
        for attempt in range(retries):
            if attempt:
                delay = wait_s * 2 ** (attempt - 1)
                print(f"{ds_id}: {error}; trying again in {delay} s")
                time.sleep(delay)
            try:
                status, ds = self.client.get_data(
                    ds_id, variables, *interval,
                    dataRepresentation=DataRepresentation.XARRAY)
            except requests.exceptions.RequestException as e:
                error = e
                continue
            if ds is not None and status["http"]["status_code"] == 200:
                return ds
            error = status["http"]
        raise RuntimeError(f"CDAWeb request failed for {ds_id} after {retries} attempts: {error}")

    def list_variables(self):
        """Print the variables that CDAWeb offers in each dataset."""
        for name, ds_id in self.datasets.items():
            print(f"\n== {name}: {ds_id}")
            for v in self.client.get_variables(ds_id):
                print("   ", v["Name"], "-", v.get("LongDescription", "")[:70])

    def seconds(self, t):
        """DatetimeIndex -> seconds since the start of the event."""
        return (t - self.start).total_seconds().values

    def dates(self, seconds):
        """Seconds since the start of the event -> datetime64 array."""
        return (self.start + pd.to_timedelta(seconds, unit="s")).values

    # ------------------------------------------------------------ quantities
    def symh(self):
        d = self.fetch("omni", ["SYM_H"])
        return times(d, "SYM_H").values, values(d, "SYM_H")

    def density(self):
        """Electron density (cm^-3), with invalid values as NaN."""
        d = self.fetch("density", ["density"])
        n = values(d, "density")
        return times(d, "density").values, np.where(n > 0, n, np.nan)

    def magnetic_field(self):
        """1 s magnetometer data in GSE."""
        return self.fetch("mag_gse", ["Mag", "coordinates"])

    def field_and_latitude(self):
        """Time, |B| (nT), magnetic latitude (rad) and SM position."""
        s = self.fetch("mag_sm", ["Magnitude", "coordinates"])
        pos = values(s, "coordinates")
        latitude = np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1))
        return times(s, "Magnitude").values, values(s, "Magnitude"), latitude, pos

    def ulf_spectrograms(self, mag, band_mHz, window_s, step_s, background_s):
        """PSD of the compressional dB and of the azimuthal (poloidal) dE.

        ``mag`` comes from :meth:`magnetic_field`. Each result is
        (time, frequency, PSD). E is measured in MGSE and treated as GSE, which
        neglects a small rotation about X.
        """
        t = self.seconds(times(mag, "Mag"))
        tu, B = uniform(t, values(mag, "Mag"), 1.0)
        _, R = uniform(t, values(mag, "coordinates"), 1.0)
        dB_parallel, *_, B0 = fac_transform(tu, B, R, background_s)

        e = self.fetch("efw", [E_FIELD])
        te = self.seconds(times(e, E_FIELD))
        teu, E = uniform(te, values(e, E_FIELD), np.median(np.diff(te)))

        def at_e_times(x):
            return np.column_stack([np.interp(teu, tu, x[:, j]) for j in range(3)])

        b_hat = unit(at_e_times(B0))
        E = fill_missing_component(E, b_hat)
        E_phi = np.einsum("ij,ij->i", E, unit(np.cross(b_hat, at_e_times(R))))

        result = []
        for ts, x in ((tu, dB_parallel), (teu, E_phi)):
            centres, f, S = psd_spectrogram(
                ts, x, window_s, step_s, band_mHz[0] * 1e-3, band_mHz[1] * 1e-3)
            result.append((self.dates(centres), f, S))
        return result

    def wfr_frequencies(self, w):
        """Frequencies (Hz) of the 65 WFR channels.

        The xarray reader may return NaN, so other sources are tried in turn.
        """
        def valid(c):
            return c.size == 65 and np.isfinite(c).all() and c.max() > 1e3

        def first_row(c):
            c = np.asarray(c, dtype=float)
            return c.reshape(-1, c.shape[-1])[0] if c.ndim > 1 else c

        da = w[WFR_B[0]]
        candidates = [np.asarray(da.coords[d].values, dtype=float).ravel()
                      for d in da.dims[1:] if d in da.coords]
        candidates += [first_row(w[n].values)
                       for n in (WFR_FREQ, "WFR_frequencies_Fixed") if n in w]
        for c in candidates:
            if valid(c):
                return c

        _, result = self.client.get_data_file(
            self.datasets["wfr"], [WFR_FREQ],
            *(t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in (self.start, self.stop)))
        response = requests.get(result["FileDescription"][0]["Name"], timeout=HTTP_TIMEOUT_S)
        response.raise_for_status()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "wfr.cdf")
            with open(path, "wb") as fh:
                fh.write(response.content)
            c = first_row(cdflib.CDF(path).varget(WFR_FREQ))
        if not valid(c):
            raise RuntimeError("Could not obtain WFR frequencies")
        return c

    def chorus_psd(self, band_Hz):
        """Total magnetic PSD (nT^2/Hz) from the WFR: time, frequency, PSD."""
        w = self.fetch("wfr", WFR_B + [WFR_FREQ])
        f = self.wfr_frequencies(w)
        total = sum(values(w, v) for v in WFR_B)
        band = (f >= band_Hz[0]) & (f <= band_Hz[1])
        return times(w, WFR_B[0]).values, f[band], total[:, band]

    def wave_normal_angle(self, min_planarity=None):
        """Wave normal angle folded to 0-90 degrees: time and angle for all 65 channels."""
        n = self.fetch("wna", ["thsvd", "plansvd"])
        angle = values(n, "thsvd")
        if min_planarity is not None:
            angle[values(n, "plansvd") < min_planarity] = np.nan
        if np.nanmax(angle) <= 1.6:
            angle = np.degrees(angle)
        return times(n, "thsvd").values, np.where(angle > 90, 180 - angle, angle)

    def _chunks(self, hours):
        """Edges that split the event every ``hours``, or at midnight if None."""
        if hours is None:
            inner = pd.date_range(self.start.normalize() + pd.Timedelta(days=1), self.stop, freq="1D")
        else:
            inner = pd.date_range(self.start, self.stop, freq=f"{hours}h")
        edges = sorted({self.start, *inner, self.stop})
        return list(zip(edges[:-1], edges[1:]))

    def emic_spectrogram(self, mag, band_Hz, window_s, step_s, background_s,
                         quantity="magnitude", chunk_hours=3):
        """PSD of the 64 Hz magnetic field: time, frequency, PSD.

        ``quantity`` is "magnitude" (|B|), "perp" (perpendicular to the
        background field) or "trace" (all components). The large files are
        downloaded in chunks of ``chunk_hours``, or per day if None.
        """
        if quantity not in ("magnitude", "perp", "trace"):
            raise ValueError(f"Unknown quantity: {quantity!r}")
        t_pos = self.seconds(times(mag, "Mag"))
        pos = values(mag, "coordinates")
        pad = pd.Timedelta(seconds=background_s)
        out_t, out_S = [], []
        for a, b in self._chunks(chunk_hours):
            print(f"EMIC: {a} -> {b}")
            h = self.fetch("mag_hires", ["Mag"], a - pad, b + pad)
            t, B = self.seconds(times(h, "Mag")), values(h, "Mag")
            ok = np.isfinite(B).all(axis=1)
            tu, B = uniform(t[ok], B[ok], 1 / 64.0)
            if quantity == "magnitude":
                magnitude = np.linalg.norm(B, axis=1)
                signals = [magnitude - running_mean(magnitude, int(background_s * 64))[:, 0]]
            else:
                R = np.column_stack([np.interp(tu, t_pos, pos[:, j]) for j in range(3)])
                parallel, azimuthal, radial, *_ = fac_transform(tu, B, R, background_s)
                signals = [azimuthal, radial] + ([parallel] if quantity == "trace" else [])
            spectra = [psd_spectrogram(tu, x, window_s, step_s, *band_Hz) for x in signals]
            centres, f = self.dates(spectra[0][0]), spectra[0][1]
            inside = (centres >= np.datetime64(a)) & (centres < np.datetime64(b))
            out_t.append(centres[inside])
            out_S.append(sum(s[2] for s in spectra)[inside])
        return np.concatenate(out_t), f, np.vstack(out_S)

    def pitch_angle_distribution(self, instrument, energy_MeV):
        """Electron flux from "rept" or "mageis" in the channel nearest to an energy.

        Returns time, pitch angle (degrees), flux with shape (time, pitch angle)
        and the energy of the channel (MeV). The flux is per MeV for REPT and
        per keV for MagEIS; values that are not positive are NaN.
        """
        name = ELECTRON_FLUX[instrument]
        d = self.fetch(instrument, [name])
        da = d[name].transpose(..., "FEDU_Energy", "FEDU_Alpha")
        energy = np.array(da.coords["FEDU_Energy"].values, dtype=float)
        energy[~(np.abs(energy) < 1e30) | (energy <= 0)] = np.nan
        if np.nanmax(energy) > 100:  # keV
            energy = energy / 1000
        channel = int(np.nanargmin(np.abs(energy - energy_MeV)))
        flux = np.array(da.values[:, channel, :], dtype=float)
        flux[~(np.abs(flux) < 1e30) | (flux <= 0)] = np.nan
        alpha = np.asarray(da.coords["FEDU_Alpha"].values, dtype=float)
        return times(d, name).values, alpha, flux, energy[channel]

    def position(self):
        """Time, L* (for ~90 degrees pitch angle) and magnetic local time."""
        p = self.fetch("rept", ["L_star", "MLT"])
        L_star = values(p, "L_star")
        if L_star.ndim > 1:
            da = p["L_star"]
            alpha = np.asarray(da.coords[da.dims[1]].values, dtype=float)
            j = int(np.nanargmin(np.abs(alpha - 90))) if alpha.size == L_star.shape[1] else 0
            L_star = L_star[:, j]
        return times(p, "L_star").values, L_star, values(p, "MLT")
