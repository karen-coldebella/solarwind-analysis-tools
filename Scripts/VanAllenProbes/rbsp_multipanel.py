#%%
#!/usr/bin/env python3
"""
Van Allen Probes multi-panel storm plot
 (a) SYM-H (OMNI)            (b) electron density (EMFISIS L4)
 (c) dB_par PSD (ULF, FAC)   (d) dE_phi PSD (ULF poloidal, FAC)
 (e) chorus PSD + fce lines  (f) chorus WNA + fce lines
 (g) EMIC PSD + ion gyrofreq (h) REPT 2 MeV electron pitch-angle distribution

Panel letters: probe A -> a)..h) ; probe B -> i)..p)

Requires: pip install cdasws xarray pandas numpy scipy matplotlib
Data come from NASA CDAWeb. NOTE: dataset IDs / variable names below are my best
knowledge -- run `python rbsp_multipanel.py --inspect` to list what CDAWeb
actually exposes and edit the CONFIG block if anything differs.
"""
#%%
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm
import matplotlib.patheffects as pe
from scipy import signal
from cdasws import CdasWs
from cdasws.datarepresentation import DataRepresentation
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms

from solarwind_tools.config import FIGURES_DIR


FS = 14   # base font size: raise or lower this one number to rescale everything
plt.rcParams.update({
    "font.size": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 2,
    "ytick.labelsize": FS - 2,
    "legend.fontsize": FS - 3,
    "figure.titlesize": FS + 2,
})

LABX = -0.09    # x position (axes fraction) of the right edge of the y labels and of UT / L* / MLT
COLOFF = 42     # distance in points from the colorbar's right edge to the left edge of its label
#%%
# ----------------------------------------------------------------- CONFIG
PROBE = "B"                                   # 'a' or 'b'
T0, T1 = "2013-10-02T10:00:00Z", "2013-10-03T04:00:00Z"
P = PROBE.upper()

DS = dict(
    omni   = "OMNI_HRO_1MIN",
    dens   = f"RBSP-{P}_DENSITY_EMFISIS-L4",
    mag_gse= f"RBSP-{P}_MAGNETOMETER_1SEC-GSE_EMFISIS-L3",   # ULF background / FAC
    mag_sm = f"RBSP-{P}_MAGNETOMETER_1SEC-SM_EMFISIS-L3",    # magnetic latitude, |B|
    mag_hr = f"RBSP-{P}_MAGNETOMETER_HIRES-GSE_EMFISIS-L3",  # 64 Hz, for EMIC
    wfr    = f"RBSP-{P}_WFR-SPECTRAL-MATRIX-DIAGONAL_EMFISIS-L2",
    wna    = f"RBSP-{P}_WNA-SURVEY_EMFISIS-L4",
    efw    = f"RBSP{P}_EFW-L3",
    rept   = f"RBSP{P}_REL03_ECT-REPT-SCI-L3",
)
V = dict(
    symh="SYM_H", dens="density",
    mag="Mag", magnitude="Magnitude", pos="coordinates",
    wfr_b=["BuBu", "BvBv", "BwBw"], wfr_f="WFR_frequencies",
    wna="thsvd", wna_f="WFR_frequencies", planarity="plansvd",
    efield="efield_in_inertial_frame_spinfit_edotb_mgse",
    fedu="FEDU", fedu_en="FEDU_Energy", fedu_alpha="FEDU_Alpha",
)

ULF_WIN_S, ULF_STEP_S = 1200, 300      # spectrogram window / step (s)
ULF_BG_S = 3600                        # running-mean window defining the background field (s)
ULF_FRANGE_MHZ = (1.0, 30.0)
EMIC_WIN_S, EMIC_STEP_S = 30, 15
EMIC_BG_S = 120
EMIC_FRANGE = (0.3, 6.0)              # Hz
EMIC_QUANTITY = "magnitude"     # "magnitude" | "trace" | "perp"
EMIC_LABELS = {
    "magnitude": "$B$ (nT$^2$/Hz)",
    "trace":     "$\\delta B$ total (nT$^2$/Hz)",
    "perp":      "$\\delta B_\\perp$ (nT$^2$/Hz)",
}
CHORUS_FRANGE = (10, 12000)            # Hz
REPT_ENERGY_MEV = 2.1
PLANARITY_MIN = 0.2                    # mask WNA where wave is not plane-like (None to disable)

# --- density: do NOT interpolate across data gaps (e.g. perigee passes)
DENS_GAP_S = 600          # break the line if two consecutive samples are > this many seconds apart
DENS_RMIN_RE = None       # optional: also mask density where geocentric distance < this (R_E); None = off

# --- CDAWeb download behaviour
FETCH_RETRIES = 6         # attempts per request
FETCH_WAIT_S = 30         # seconds between attempts
HTTP_TIMEOUT_S = 600      # request timeout (s)

try:
    cdas = CdasWs(timeout=HTTP_TIMEOUT_S)
except TypeError:                      # older cdasws without the timeout argument
    cdas = CdasWs()
    cdas._timeout = HTTP_TIMEOUT_S

T0n, T1n = pd.Timestamp(T0).tz_localize(None), pd.Timestamp(T1).tz_localize(None)

#%%
# ----------------------------------------------------------------- helpers
def inspect():
    for k, d in DS.items():
        print(f"\n== {k}: {d}")
        try:
            for v in cdas.get_variables(d):
                print("   ", v["Name"], "-", v.get("LongDescription", "")[:70])
        except Exception as e:
            print("    (not found)", e)
    print("\nAll RBSP datasets:")
    for d in cdas.get_datasets(observatoryGroup="Van Allen Probes (RBSP)"):
        print("   ", d["Id"])


def fetch(ds_id, var_list, t0=T0, t1=T1, retries=FETCH_RETRIES, wait=FETCH_WAIT_S):
    """Download from CDAWeb (cdasws uses a temporary file that is deleted after reading).
    Retries on connection drops / non-200 answers."""
    last = None
    for k in range(retries):
        try:
            status, ds = cdas.get_data(ds_id, var_list, t0, t1,
                                       dataRepresentation=DataRepresentation.XARRAY)
            if ds is not None and status["http"]["status_code"] == 200:
                return ds
            last = RuntimeError(f"CDAWeb request failed for {ds_id}: {status['http']}")
        except Exception as e:          # ConnectionError, timeouts, etc.
            last = e
        print(f"[fetch] {ds_id}: attempt {k + 1}/{retries} failed "
              f"({type(last).__name__}); retrying in {wait} s")
        if k < retries - 1:
            time.sleep(wait)
    raise RuntimeError(f"Failed to download {ds_id} after {retries} attempts") from last


def arr(ds, var):
    a = np.asarray(ds[var].values, dtype=float)
    a[np.abs(a) > 1e30] = np.nan                     # CDF fill values
    return a


def tindex(ds, var):
    return pd.DatetimeIndex(ds[var].coords[ds[var].dims[0]].values)


def tsec(t):                                         # DatetimeIndex -> seconds since T0
    return (t - T0n).total_seconds().values


def finite_interp(t, x):
    """Linear gap fill along axis 0 (x: (N,) or (N,k)). All-NaN columns stay NaN."""
    x = np.array(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() < 2:
            x[:, j] = np.nan
            continue
        x[:, j] = np.interp(t, t[ok], x[ok, j])
    return x.squeeze()


def uniform(t, x, dt):
    tg = np.arange(t[0], t[-1], dt)
    return tg, np.column_stack([np.interp(tg, t, finite_interp(t, x[:, j]))
                                for j in range(x.shape[1])]) if x.ndim == 2 \
        else np.interp(tg, t, finite_interp(t, x))


def break_at_gaps(t, x, max_gap_s):
    """Insert a NaN between consecutive samples separated by more than max_gap_s,
    so that matplotlib does not draw a line across the gap (no interpolation)."""
    t = pd.DatetimeIndex(t)
    x = np.asarray(x, dtype=float)
    order = np.argsort(t.values)
    t, x = t[order], x[order]
    dt = np.diff(t.values).astype("timedelta64[ns]").astype(float) / 1e9
    idx = np.where(dt > max_gap_s)[0]
    if idx.size == 0:
        return t.values, x
    t_mid = t.values[idx] + (t.values[idx + 1] - t.values[idx]) // 2
    return np.insert(t.values, idx + 1, t_mid), np.insert(x, idx + 1, np.nan)


def mask_near_earth(t, x, tpos, pos, rmin_re):
    """Set x to NaN where the spacecraft is closer than rmin_re (Earth radii)."""
    r = np.linalg.norm(pos, axis=1)
    if np.nanmedian(r) > 100:                        # position in km -> R_E
        r = r / 6371.2
    ok = np.isfinite(r)
    tp = pd.DatetimeIndex(tpos).values.astype("datetime64[ns]").astype("int64").astype(float)
    tq = pd.DatetimeIndex(t).values.astype("datetime64[ns]").astype("int64").astype(float)
    ri = np.interp(tq, tp[ok], r[ok])
    x = np.array(x, dtype=float)
    x[ri < rmin_re] = np.nan
    return x


def fac_transform(t, B, R, bg_s):
    """Field-aligned coordinates. t uniform (s), B,R: (N,3) in the SAME system.
    par = along background B ; phi = azimuthal (eastward, b x r) ; rad = completes right-handed set.
    Returns dpar, dphi, drad (fluctuation = signal - running mean) and b_hat."""
    dt = np.median(np.diff(t))
    w = max(int(bg_s / dt), 3)
    B0 = pd.DataFrame(B).rolling(w, center=True, min_periods=1).mean().values
    bh = B0 / np.linalg.norm(B0, axis=1, keepdims=True)
    ephi = np.cross(bh, R)
    ephi /= np.linalg.norm(ephi, axis=1, keepdims=True)
    erad = np.cross(ephi, bh)
    dB = B - B0
    return (np.einsum("ij,ij->i", dB, bh),
            np.einsum("ij,ij->i", dB, ephi),
            np.einsum("ij,ij->i", dB, erad), bh, B0)


def psd_spectrogram(t, x, win_s, step_s, fmin, fmax):
    """Sliding-window PSD (Hann, linear detrend). NaNs are gap-filled; windows that were mostly gap are masked."""
    dt = np.median(np.diff(t))
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        raise RuntimeError("psd_spectrogram: input is entirely NaN")
    x_f = np.interp(t, t[ok], x[ok]) if not ok.all() else x

    nper = int(win_s / dt)
    nover = nper - max(int(step_s / dt), 1)
    f, tt, S = signal.spectrogram(x_f, fs=1 / dt, window="hann", nperseg=nper,
                                  noverlap=nover, detrend="linear", scaling="density")

    # fraction of real (non-interpolated) samples in each window
    step = nper - nover
    starts = np.arange(S.shape[-1]) * step
    good = np.array([ok[s:s + nper].mean() for s in starts])
    S[:, good < 0.7] = np.nan                       # drop windows with >30% filled data

    k = (f >= fmin) & (f <= fmax)
    times = T0n + pd.to_timedelta(t[0] + tt, unit="s")
    return times.values, f[k], S[k].T


def mean_field_lines(t_mag, Bmag_nT, mlat_rad):
    """Equatorial electron gyrofrequency (dipole mapping of local |B|) and ion gyrofreqs (local)."""
    Beq = Bmag_nT * np.cos(mlat_rad) ** 6 / np.sqrt(1 + 3 * np.sin(mlat_rad) ** 2)
    fce_eq = 27.99 * Beq                      # Hz  (28 Hz/nT)
    fcH = 0.015232 * Bmag_nT                  # Hz  (H+ local)
    return fce_eq, fcH, fcH / 4.0, fcH / 16.0


def clim(Z, lo=2, hi=99):
    z = Z[np.isfinite(Z) & (Z > 0)]
    return np.percentile(z, lo), np.percentile(z, hi)


#%%
# ----------------------------------------------------------------- data loaders
def load_symh():
    d = fetch(DS["omni"], [V["symh"]])
    return tindex(d, V["symh"]).values, arr(d, V["symh"])


def load_density():
    d = fetch(DS["dens"], [V["dens"]])
    t, n = tindex(d, V["dens"]).values, arr(d, V["dens"])
    n = np.where(n > 0, n, np.nan)                  # invalid / fill -> NaN (log axis)
    return t, n


def load_mag1s():
    g = fetch(DS["mag_gse"], [V["mag"], V["pos"]])
    s = fetch(DS["mag_sm"], [V["magnitude"], V["pos"]])
    return g, s


def ulf_panels(g):
    tB = tindex(g, V["mag"]); ts = tsec(tB)
    B, R = arr(g, V["mag"]), arr(g, V["pos"])
    tu, B_u = uniform(ts, B, 1.0)
    _, R_u = uniform(ts, R, 1.0)
    dpar, dphi, _, _, _ = fac_transform(tu, B_u, R_u, ULF_BG_S)
    cE = fetch(DS["efw"], [V["efield"]])
    E = arr(cE, V["efield"])
    print("E shape:", E.shape)
    print("finite per column:", np.isfinite(E).sum(axis=0))

    tE = tsec(tindex(cE, V["efield"])); E = arr(cE, V["efield"])
    teu, E_u = uniform(tE, E, np.median(np.diff(tE)))
    # background B and R at E times -> azimuthal direction for E
    # (EFW is MGSE; treated here as GSE -- small rotation about X, see notes)
    Ri = np.column_stack([np.interp(teu, tu, R_u[:, j]) for j in range(3)])
    # E fluctuation in FAC: use the B-derived basis, applied to E (not E - mean(E))
    w = max(int(ULF_BG_S / 1.0), 3)
    B0 = pd.DataFrame(B_u).rolling(w, center=True, min_periods=1).mean().values
    B0i = np.column_stack([np.interp(teu, tu, B0[:, j]) for j in range(3)])
    bh = B0i / np.linalg.norm(B0i, axis=1, keepdims=True)

    # Reconstruct any all-NaN column of E from E . B = 0
    bad = ~np.isfinite(E_u).any(axis=0)
    if bad.sum() == 1:
        k = int(np.where(bad)[0][0])
        others = [i for i in range(3) if i != k]
        with np.errstate(divide="ignore", invalid="ignore"):
            Ek = -(E_u[:, others] * bh[:, others]).sum(axis=1) / bh[:, k]
        Ek[np.abs(bh[:, k]) < 0.2] = np.nan
        E_u[:, k] = Ek
    elif bad.sum() > 1:
        raise RuntimeError(f"E-field columns {np.where(bad)[0]} are entirely NaN")

    ephi = np.cross(bh, Ri)
    ephi /= np.linalg.norm(ephi, axis=1, keepdims=True)
    Ephi = np.einsum("ij,ij->i", E_u, ephi)
    print("Ephi finite fraction:", np.isfinite(Ephi).mean())

    fmin, fmax = [x * 1e-3 for x in ULF_FRANGE_MHZ]
    SB = psd_spectrogram(tu, dpar, ULF_WIN_S, ULF_STEP_S, fmin, fmax)
    SE = psd_spectrogram(teu, Ephi, ULF_WIN_S, ULF_STEP_S, fmin, fmax)
    return SB, SE


def wfr_freqs(w):
    """WFR channel frequencies (Hz), with fallbacks because the xarray reader returns NaN."""
    def valid(c):
        c = np.asarray(c, dtype=float).ravel()
        return c.size == 65 and np.isfinite(c).all() and c.max() > 1e3
    # 1) coordinate attached to the frequency dimension of BuBu
    da = w[V["wfr_b"][0]]
    for name in da.dims[1:]:
        if name in da.coords and valid(da.coords[name].values):
            return np.asarray(da.coords[name].values, dtype=float)
    # 2) the variables themselves
    for name in (V["wfr_f"], "WFR_frequencies_Fixed"):
        if name in w:
            c = np.asarray(w[name].values, dtype=float)
            c = c.reshape(-1, c.shape[-1])[0] if c.ndim > 1 else c
            if valid(c):
                return c
    # 3) read it straight from the CDF file (temporary file in the system temp folder)
    import os, tempfile, requests, cdflib
    status, res = cdas.get_data_file(DS["wfr"], [V["wfr_f"]], T0, T1)
    url = res["FileDescription"][0]["Name"]
    path = os.path.join(tempfile.gettempdir(), os.path.basename(url))
    with open(path, "wb") as fh:
        fh.write(requests.get(url, timeout=HTTP_TIMEOUT_S).content)
    c = np.asarray(cdflib.CDF(path).varget(V["wfr_f"]), dtype=float)
    c = c.reshape(-1, c.shape[-1])[0] if c.ndim > 1 else c
    if not valid(c):
        raise RuntimeError("Could not obtain WFR frequencies")
    return c


def chorus_panels():
    w = fetch(DS["wfr"], V["wfr_b"] + [V["wfr_f"]])
    t = tindex(w, V["wfr_b"][0]).values
    f = wfr_freqs(w)
    print("WFR freqs:", len(f), f[:3], f[-3:], "NaNs:", np.isnan(f).sum())
    Btot = sum(arr(w, v) for v in V["wfr_b"])                 # nT^2/Hz
    k = (f >= CHORUS_FRANGE[0]) & (f <= CHORUS_FRANGE[1])
    n = fetch(DS["wna"], [V["wna"], V["planarity"]])
    tn = tindex(n, V["wna"]).values
    wna = arr(n, V["wna"])
    if PLANARITY_MIN is not None:
        wna[arr(n, V["planarity"]) < PLANARITY_MIN] = np.nan
    if wna.shape[1] != len(f):
        raise RuntimeError(f"WNA has {wna.shape[1]} freq bins, WFR has {len(f)}")
    if np.nanmax(wna) <= 1.6:            # radians -> degrees
        wna = np.degrees(wna)
    wna = np.where(wna > 90, 180 - wna, wna)   # fold to 0-90 deg
    return (t, f[k], Btot[:, k]), (tn, f[k], wna[:, k])


def emic_panel(g):
    """64 Hz magnetometer, processed in chunks of at most one day (files are large)."""
    tg = tsec(tindex(g, V["mag"])); Rg = arr(g, V["pos"])
    midnights = pd.date_range(T0n.normalize() + pd.Timedelta(days=1), T1n, freq="1D")
    edges = sorted(set([T0n, *midnights, T1n]))
    out_t, out_S = [], []
    psd = lambda x: psd_spectrogram(tu, x, EMIC_WIN_S, EMIC_STEP_S, *EMIC_FRANGE)
    for a, b in zip(edges[:-1], edges[1:]):
        pad = pd.Timedelta(seconds=EMIC_BG_S)
        h = fetch(DS["mag_hr"], [V["mag"]],
                  (a - pad).strftime("%Y-%m-%dT%H:%M:%SZ"), (b + pad).strftime("%Y-%m-%dT%H:%M:%SZ"))
        t = tsec(tindex(h, V["mag"])); B = arr(h, V["mag"])
        ok = np.all(np.isfinite(B), axis=1)
        t, B = t[ok], B[ok]
        tu, Bu = uniform(t, B, 1 / 64.0)
        if EMIC_QUANTITY == "magnitude":
            Bm = np.linalg.norm(Bu, axis=1)
            Bm = Bm - pd.Series(Bm).rolling(int(EMIC_BG_S * 64), center=True,
                                            min_periods=1).mean().values
            tt, f, S = psd(Bm)
        else:
            Ri = np.column_stack([np.interp(tu, tg, Rg[:, j]) for j in range(3)])
            dpar, dphi, drad, _, _ = fac_transform(tu, Bu, Ri, EMIC_BG_S)
            tt, f, S = psd(dphi)
            S = S + psd(drad)[2]
            if EMIC_QUANTITY == "trace":
                S = S + psd(dpar)[2]
        m = (tt >= np.datetime64(a)) & (tt < np.datetime64(b))
        out_t.append(tt[m]); out_S.append(S[m])
    if not out_t:
        raise RuntimeError("No EMIC data segments; check T0/T1")
    return np.concatenate(out_t), f, np.vstack(out_S)


def rept_panel():
    r = fetch(DS["rept"], [V["fedu"]])
    da = r[V["fedu"]].transpose("Epoch", "FEDU_Energy", "FEDU_Alpha")
    print("FEDU dims:", da.dims, "shape:", da.shape)
    t = tindex(r, V["fedu"]).values
    F = np.asarray(da.values, dtype=float)
    F[np.abs(F) > 1e30] = np.nan                       # fill values
    en = np.asarray(da.coords[da.dims[1]].values, dtype=float)   # energy axis
    al = np.asarray(da.coords[da.dims[2]].values, dtype=float)   # pitch-angle axis
    print("energies (MeV):", en)
    print("pitch angles:", al)
    ie = int(np.nanargmin(np.abs(en - REPT_ENERGY_MEV)))
    print(f"REPT channel used: {en[ie]:.2f} MeV")
    return t, al, F[:, ie, :]

#%%
# ----------------------------------------------------------------- plotting

def pcm(ax, cax, t, y, Z, label, cmap="jet", logy=False, norm=None, ylab=None, vlim=None):
    if norm is None:
        vmin, vmax = vlim if vlim is not None else clim(Z)
        norm = LogNorm(vmin, vmax)
    im = ax.pcolormesh(t, y, Z.T, norm=norm, cmap=cmap, shading="nearest", rasterized=True)
    cb = plt.colorbar(im, cax=cax, extend="both")
    cb.set_label(label, fontsize=FS - 2, rotation=270, va="bottom")
    cb.ax.tick_params(labelsize=FS - 3)
    off = mtransforms.ScaledTranslation(COLOFF / 72, 0, cb.ax.figure.dpi_scale_trans)
    cb.ax.yaxis.set_label_coords(1.0, 0.5, transform=cb.ax.transAxes + off)
    if logy: ax.set_yscale("log")
    ax.set_ylabel(ylab)

def load_position():
    """L* and MLT from the REPT L3 file."""
    p = fetch(DS["rept"], ["L_star", "MLT"])
    t = tindex(p, "L_star").values
    Ls, mlt = arr(p, "L_star"), arr(p, "MLT")
    if Ls.ndim > 1:                                   # one value per pitch angle -> take ~90 deg
        da = p["L_star"]
        axv = np.asarray(da.coords[da.dims[1]].values, dtype=float)
        j = int(np.nanargmin(np.abs(axv - 90))) if axv.size == Ls.shape[1] else 0
        Ls = Ls[:, j]
    print("L* range:", np.nanmin(Ls), np.nanmax(Ls), " MLT range:", np.nanmin(mlt), np.nanmax(mlt))
    return t, Ls, mlt


def add_position_axis(axb, t_pos, Lstar, mlt, date_label):
    """Tick labels: HH:MM / L* / MLT, with row names to the left."""
    tnum = mdates.date2num(t_pos)
    ok = np.isfinite(Lstar) & np.isfinite(mlt) & (Lstar > 0)
    tnum, Ls = tnum[ok], Lstar[ok]
    ang = np.unwrap(mlt[ok] * np.pi / 12)

    def fmt(x, pos=None):
        L = np.interp(x, tnum, Ls)
        m = (np.interp(x, tnum, ang) * 12 / np.pi) % 24
        return f"{mdates.num2date(x).strftime('%H:%M')}\n{L:.1f}\n{m:.1f}"

    fs = FS - 2
    axb.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    axb.tick_params(axis="x", labelsize=fs)
    for i, name in enumerate(("UT", "L*", "MLT")):
        axb.annotate(name, xy=(LABX, 0), xycoords="axes fraction",
                     xytext=(0, -(7 + i * 1.25 * fs)), textcoords="offset points",
                     ha="right", va="top", fontsize=fs)
    axb.set_xlabel(date_label, labelpad=8 * FS / 9 + 22)


def main():
    symh_t, symh = load_symh()
    dens_t, dens = load_density()
    g, s = load_mag1s()
    (tB, fB, SB), (tE, fE, SE) = ulf_panels(g)
    (tc, fc, Sc), (tn, fn, wna) = chorus_panels()
    te, fe, Se = emic_panel(g)
    tr, alpha, flux = rept_panel()
    tp, Lstar, mlt = load_position()

    # field-line quantities for the overlay lines (from 1 s SM magnetometer)
    tm = tindex(s, V["magnitude"]).values
    Bmag = arr(s, V["magnitude"]); pos = arr(s, V["pos"])
    mlat = np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1))
    fce_eq, fH, fHe, fO = mean_field_lines(tm, Bmag, mlat)

    # density: no interpolation across gaps / perigee
    if DENS_RMIN_RE is not None:
        dens = mask_near_earth(dens_t, dens, tm, pos, DENS_RMIN_RE)
    dens_t_plot, dens_plot = break_at_gaps(dens_t, dens, DENS_GAP_S)

    fig = plt.figure(figsize=(11, 17))
    gs = fig.add_gridspec(8, 2, width_ratios=[1, 0.015], hspace=0.12, wspace=0.02)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(8)]
    cx = [fig.add_subplot(gs[i, 1]) for i in range(8)]
    for a in ax[1:]: a.sharex(ax[0])

    # (a) SYM-H
    ax[0].plot(symh_t, symh, "k", lw=1); ax[0].axhline(0, c="gray", lw=.5)
    ax[0].set_ylabel("SYM-H (nT)"); cx[0].axis("off")

    # (b) density -- line is broken where there is no data (perigee)
    ax[1].semilogy(dens_t_plot, dens_plot, "k", lw=.8)
    ax[1].set_ylim(1, 5e4); ax[1].set_ylabel("$n_e$ (cm$^{-3}$)"); cx[1].axis("off")

    # (c), (d) ULF
    pcm(ax[2], cx[2], tB, fB, SB, "$\\delta B_\\parallel$ (nT$^2$/Hz)",
        ylab="f (Hz)", vlim=(1e-1, 1e4))
    pcm(ax[3], cx[3], tE, fE, SE, "$\\delta E_\\phi$ (mV$^2$/m$^2$/Hz)",
        ylab="f (Hz)", vlim=(1e-1, 1e4))
    for a in (ax[2], ax[3]):
        a.set_ylim(0.004, 0.020)
        a.yaxis.set_label_coords(LABX, 0.5)

    # (e), (f) chorus
    pcm(ax[4], cx[4], tc, fc, Sc, "$B$ (nT$^2$/Hz)", logy=True,
        ylab="f (Hz)", vlim=(1e-9, 1e-3))
    pcm(ax[5], cx[5], tn, fn, wna, "WNA (deg)", logy=True, ylab="f (Hz)",
        norm=plt.Normalize(0, 90))
    for a in (ax[4], ax[5]):
        a.plot(tm, fce_eq, c="purple", lw=2.5, label="1 $f_{ce}$ (Hz)", path_effects=[])
        a.plot(tm, 0.5 * fce_eq, c="grey", lw=2.5, label="0.5 $f_{ce}$ (Hz)", path_effects=[])
        a.set_ylim(1e1, 1e4)
        a.yaxis.set_label_coords(LABX, 0.5)
        a.legend(loc="upper right", fontsize=10, facecolor="white",
                 framealpha=0.9, labelcolor="black")

    # (g) EMIC
    pcm(ax[6], cx[6], te, fe, Se, EMIC_LABELS[EMIC_QUANTITY], logy=True,
        ylab="f (Hz)", vlim=(1e-4, 1e2))
    for y, c, lab in ((fH,  "red",     "$f_{cH^+}$ (Hz)"),
                      (fHe, "yellow",  "$f_{cHe^+}$ (Hz)"),
                      (fO,  "magenta", "$f_{cO^+}$ (Hz)")):
        ax[6].plot(tm, y, c=c, lw=2.5, label=lab, path_effects=[])
    ax[6].set_ylim(*EMIC_FRANGE)
    ax[6].legend(loc="upper right", fontsize=10, facecolor="white",
                 framealpha=0.9, labelcolor="black")

    # (h) REPT PAD
    pcm(ax[7], cx[7], tr, alpha, flux,
        f"Flux {REPT_ENERGY_MEV} MeV\n(cm$^{{-2}}$s$^{{-1}}$sr$^{{-1}}$MeV$^{{-1}}$)",
        ylab="Pitch angle (°)", vlim=(1e1, 1e5))
    ax[7].set_ylim(0, 180)
    ax[7].set_yticks([0, 90, 180])

    # panel letters: probe A -> a)..h) ; probe B -> i)..p)
    letters = "abcdefgh" if PROBE.lower() == "a" else "ijklmnop"
    for i, a in enumerate(ax):
        a.text(0.01, 0.92, f"({letters[i]})", transform=a.transAxes, fontweight="bold",
               va="top", bbox=dict(fc="w", alpha=.7, ec="none"))
        a.set_xlim(np.datetime64(T0n), np.datetime64(T1n))
        a.yaxis.set_label_coords(LABX, 0.5)          # same x for every y label
        if i < 7: plt.setp(a.get_xticklabels(), visible=False)
    ax[7].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))

    fmt_t = lambda s: pd.Timestamp(s).strftime("%Y-%m-%d %H:%M")
    bottom_label = f"VAP-{P}, {fmt_t(T0)} UT to {fmt_t(T1)} UT"
    add_position_axis(ax[7], tp, Lstar, mlt, bottom_label)

    fmt_f = lambda s: pd.Timestamp(s).strftime("%Y%m%d_%H%M")
    fname = f"rbsp_multipanel_{PROBE}_{fmt_f(T0)}_{fmt_f(T1)}.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / fname, dpi=200, bbox_inches="tight")
    print("saved", fname)


if __name__ == "__main__":
    inspect() if "--inspect" in sys.argv else main()
# %%

#%%

# %%


'''
Artigo Lígia
com Mageis no painel A
'''

# %%

#!/usr/bin/env python3
"""
Van Allen Probes - figura multipainel de tempestade (artigo Lígia)
===================================================================

Painéis (de cima para baixo):
 (a) distribuição de pitch angle de elétrons de 2.1 MeV  (MagEIS L3, FEDU)
 (b) PSD de chorus + linhas 0.5 fce e 0.1 fce + densidade eletrônica (eixo direito)
 (c) PSD de EMIC (eixo de frequência LOG) + girofrequências de H+, He+, O+
     (linha instrumental espúria entre 1 e 2 Hz removida, ver EMIC_LINE_*)
 (d) ULF modo compressional (PSD de dB_par, coordenadas FAC)
 (e) ULF modo poloidal     (PSD de dE_phi,  coordenadas FAC)
Eixo x: UT / L* / MLT

Dependências:  pip install cdasws xarray pandas numpy scipy matplotlib cdflib requests
Dados:         NASA CDAWeb. Rode `python rbsp_multipanel.py --inspect` para listar
               o que o CDAWeb expõe e ajuste o bloco CONFIG se algo for diferente.

----------------------------------------------------------------------------
ONDE AJUSTAR O QUÊ  (guia rápido)
----------------------------------------------------------------------------
Tudo que é limite de eixo y e de colorbar está na seção
"3) LIMITES DE EIXO Y E COLORBAR" do CONFIG, logo abaixo. Resumo:

 Painel | Limites da colorbar (cor)   | Limites do eixo y
 -------+-----------------------------+----------------------------------------
 (a)    | FLUX_VLIM                   | FLUX_YLIM  (+ FLUX_YTICKS)
 (b)    | CHORUS_VLIM                 | CHORUS_YLIM  (eixo esq.) / DENS_YLIM (dir.)
 (c)    | EMIC_VLIM                   | EMIC_YLIM  (escala log: mínimo > 0)
 (d)    | ULF_B_VLIM                  | ULF_YLIM  (compartilhado com (e))
 (e)    | ULF_E_VLIM                  | ULF_YLIM

 Se um VLIM for None, a colorbar é automática (percentis 2-99 dos dados).
 Posição do rótulo da colorbar: COLOFF.   Alinhamento dos rótulos y: LABX.
 Distância painel-colorbar: CB_GAP (padrão) e CB_GAP_OVERRIDE (por painel;
 o painel (b) usa um valor maior para não cobrir o eixo y direito da densidade).
 Fonte do eixo y da densidade (painel b, direita): DENS_LABEL_FS e DENS_TICK_FS.
 Linha instrumental do EMIC: parâmetros EMIC_LINE_* na seção 4.
"""
#%%
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm
from scipy import signal
from cdasws import CdasWs
from cdasws.datarepresentation import DataRepresentation
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms

from solarwind_tools.config import FIGURES_DIR


# ============================================================================
# 0) ESTILO DA FIGURA
# ============================================================================
FS = 14   # tamanho base da fonte: mude só este número para reescalar tudo
plt.rcParams.update({
    "font.size": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 2,
    "ytick.labelsize": FS - 2,
    "legend.fontsize": FS - 3,
    "figure.titlesize": FS + 2,
})

LABX = -0.09    # posição x (fração do eixo) da borda direita dos rótulos do eixo y
                # e dos nomes UT / L* / MLT. Mais negativo = mais afastado.
COLOFF = 42     # distância (pontos) entre a borda direita da colorbar e o início
                # do rótulo dela. Aumente se o rótulo encostar nos números.

# ---- Posição das colorbars (distância entre a borda direita do painel e a colorbar) ----
# Em fração da largura da figura (0.012 ~ 0.14 pol numa figura de 12 pol).
# Aumente para afastar, diminua para aproximar.
CB_GAP = 0.018                         # padrão: painéis (a), (c), (d), (e)
CB_GAP_OVERRIDE = {1: 0.066}           # exceções por painel (0 = a, 1 = b, ...).
                                       # Painel (b): mais afastado, por causa do eixo y direito
                                       # (densidade). Diminua se ainda sobrar espaço, aumente
                                       # se a colorbar encostar nos números/rótulo da densidade.

# ---- Fonte do eixo y da densidade (painel b, lado direito) ----
DENS_LABEL_FS = FS - 3                 # rótulo "n_e (cm^-3)"   (padrão do resto: FS = 14)
DENS_TICK_FS  = FS - 5                 # números do eixo        (padrão do resto: FS - 2 = 12)

# ============================================================================
# CONFIG
# ============================================================================

# ---------------------------------------------------------------- 1) EVENTO
PROBE = "b"                                   # 'a' ou 'b'
#T0, T1 = "2015-08-15T08:00:00Z", "2015-08-16T19:30:00Z"   # intervalo (UT)
T0, T1 = "2014-11-14T23:00:00Z", "2014-11-16T08:20:00Z"   # intervalo (UT)
P = PROBE.upper()

# ---------------------------------------------------------------- 2) DATASETS / VARIÁVEIS
DS = dict(
    dens   = f"RBSP-{P}_DENSITY_EMFISIS-L4",
    mag_gse= f"RBSP-{P}_MAGNETOMETER_1SEC-GSE_EMFISIS-L3",   # fundo ULF / coordenadas FAC
    mag_sm = f"RBSP-{P}_MAGNETOMETER_1SEC-SM_EMFISIS-L3",    # latitude magnética, |B|
    mag_hr = f"RBSP-{P}_MAGNETOMETER_HIRES-GSE_EMFISIS-L3",  # 64 Hz, para EMIC
    wfr    = f"RBSP-{P}_WFR-SPECTRAL-MATRIX-DIAGONAL_EMFISIS-L2",
    efw    = f"RBSP{P}_EFW-L3",
    rept   = f"RBSP{P}_REL03_ECT-REPT-SCI-L3",               # usado só para L* e MLT
    mageis = f"RBSP{P}_REL04_ECT-MAGEIS-L3",                 # fluxo de elétrons com pitch angle
)
V = dict(
    dens="density",
    mag="Mag", magnitude="Magnitude", pos="coordinates",
    wfr_b=["BuBu", "BvBv", "BwBw"], wfr_f="WFR_frequencies",
    efield="efield_in_inertial_frame_spinfit_edotb_mgse",
)

# ============================================================================
# 3) LIMITES DE EIXO Y E COLORBAR   <<<<<  AJUSTE AQUI  >>>>>
# ============================================================================
# Regra: *_VLIM = (mínimo, máximo) da colorbar (escala LOG, mesma unidade do rótulo)
#        *_YLIM = (mínimo, máximo) do eixo y do painel
# Colorbar automática: use None  (percentis 2-99 dos dados).

# ---- Painel (a): fluxo de elétrons MagEIS vs pitch angle ----
FLUX_ENERGY_MEV = 2.1                  # canal MagEIS mais próximo desta energia é usado
FLUX_VLIM  = (1e-2, 1e3)               # <<< COLORBAR do painel (a), (cm^2 s sr keV)^-1
FLUX_YLIM  = (20, 160)                  # eixo y do painel (a): pitch angle (graus)
FLUX_YTICKS = [0, 60, 90, 120]             # marcas do eixo y do painel (a)

# ---- Painel (b): chorus + densidade ----
CHORUS_VLIM = (1e-10, 1e-5)            # colorbar do chorus, nT^2/Hz
CHORUS_YLIM = (10, 12000)              # eixo y esquerdo (frequência, Hz, escala log)
DENS_YLIM   = (1, 5e4)                 # eixo y direito (densidade, cm^-3, escala log)

# ---- Painel (c): EMIC ----
EMIC_VLIM = (1e-4, 1e2)                # colorbar do EMIC, nT^2/Hz
EMIC_YLIM = (0.3, 3.0)                 # eixo y (Hz, escala LOG -> o mínimo precisa ser > 0)

# ---- Painéis (d) e (e): ULF ----
ULF_B_VLIM = (1e-1, 1e4)               # colorbar de dB_par (compressional), nT^2/Hz
ULF_E_VLIM = (1e-1, 1e4)               # colorbar de dE_phi (poloidal), mV^2/m^2/Hz
ULF_YLIM   = (0.004, 0.020)            # eixo y de (d) e (e), Hz (= 4 a 20 mHz)

# ---------------------------------------------------------------- 4) PROCESSAMENTO
# Estes parâmetros definem a banda CALCULADA. Os limites MOSTRADOS são os *_YLIM acima.
# Dica: a banda calculada deve conter a banda mostrada, senão aparecem áreas vazias.
ULF_WIN_S, ULF_STEP_S = 1200, 300      # janela / passo do espectrograma ULF (s)
ULF_BG_S = 3600                        # janela da média móvel que define o campo de fundo (s)
ULF_FRANGE_MHZ = (1.0, 30.0)           # banda calculada para ULF (mHz)
EMIC_WIN_S, EMIC_STEP_S = 30, 15       # janela / passo do espectrograma EMIC (s)
EMIC_BG_S = 120                        # janela do campo de fundo para EMIC (s)
EMIC_FRANGE = (0.05, 3.0)              # banda calculada para EMIC (Hz)
EMIC_QUANTITY = "magnitude"            # "magnitude" | "trace" | "perp"
EMIC_CHUNK_H = 3                       # horas por requisição do magnetômetro de 64 Hz
                                       # (diminua se o CDAWeb ainda derrubar a conexão)
EMIC_LABELS = {
    "magnitude": "$B$ (nT$^2$/Hz)",
    "trace":     "$\\delta B$ total (nT$^2$/Hz)",
    "perp":      "$\\delta B_\\perp$ (nT$^2$/Hz)",
}

# ---- Linha instrumental espúria do EMIC (traço horizontal entre 1 e 2 Hz) ----
# Uma falha do instrumento aparece numa frequência FIXA durante todo o período,
# enquanto EMIC real é intermitente e acompanha a girofrequência (que varia com |B|).
# A rotina calcula o espectro mediano no tempo, procura bins de frequência que se
# destacam do "chão" vizinho e os substitui por interpolação em frequência.
EMIC_LINE_FIX    = True                # False desliga a correção
EMIC_LINE_AUTO   = True                # detecta a linha automaticamente
EMIC_LINE_SEARCH = (1.0, 2.0)          # faixa (Hz) onde procurar a linha
EMIC_LINE_FACTOR = 3.0                 # bin é "linha" se a mediana > FACTOR x chão local
                                       # (diminua p/ pegar linhas fracas, aumente p/ ser mais seletivo)
EMIC_LINE_BASEWIN = 21                 # largura (bins) do filtro de mediana que estima o chão
EMIC_LINE_PAD    = 1                   # bins vizinhos removidos junto com cada bin detectado
EMIC_LINE_MANUAL = []                  # faixas fixas a remover, ex.: [(1.40, 1.55)] (Hz)
EMIC_LINE_MODE   = "interp"            # "interp" = preenche por interpolação | "nan" = deixa vazio

CHORUS_FRANGE = (10, 12000)            # banda usada do WFR para chorus (Hz)
DENS_LW = 0.6                          # espessura da linha de densidade

cdas = CdasWs()
T0n, T1n = pd.Timestamp(T0).tz_localize(None), pd.Timestamp(T1).tz_localize(None)


# ============================================================================
# HELPERS GENÉRICOS
# ============================================================================
def inspect():
    """Lista variáveis de cada dataset de DS e todos os datasets RBSP do CDAWeb."""
    for k, d in DS.items():
        print(f"\n== {k}: {d}")
        try:
            for v in cdas.get_variables(d):
                print("   ", v["Name"], "-", v.get("LongDescription", "")[:70])
        except Exception as e:
            print("    (not found)", e)
    print("\nAll RBSP datasets:")
    for d in cdas.get_datasets(observatoryGroup="Van Allen Probes (RBSP)"):
        print("   ", d["Id"])


def fetch(ds_id, var_list, t0=T0, t1=T1, retries=5):
    """Baixa variáveis do CDAWeb como xarray.Dataset.
    Tenta de novo (espera 5, 10, 20, 40 s) se a conexão cair ou o servidor responder erro."""
    import time
    import requests
    last = None
    for i in range(retries):
        try:
            status, ds = cdas.get_data(ds_id, var_list, t0, t1,
                                       dataRepresentation=DataRepresentation.XARRAY)
            if ds is not None and status["http"]["status_code"] == 200:
                return ds
            last = RuntimeError(f"CDAWeb request failed for {ds_id}: {status['http']}")
        except requests.exceptions.RequestException as e:
            last = e
        wait = 5 * 2 ** i
        print(f"  fetch {ds_id} falhou ({type(last).__name__}); tentativa {i + 1}/{retries}, "
              f"aguardando {wait}s...")
        time.sleep(wait)
    raise RuntimeError(f"CDAWeb request failed for {ds_id} after {retries} tries: {last}")


def arr(ds, var):
    """Variável como array float; valores de preenchimento do CDF (|x|>1e30) viram NaN."""
    a = np.asarray(ds[var].values, dtype=float)
    a[np.abs(a) > 1e30] = np.nan
    return a


def tindex(ds, var):
    """Eixo de tempo (DatetimeIndex) da variável."""
    return pd.DatetimeIndex(ds[var].coords[ds[var].dims[0]].values)


def tsec(t):
    """DatetimeIndex -> segundos desde T0."""
    return (t - T0n).total_seconds().values


def finite_interp(t, x):
    """Preenche NaN por interpolação linear no eixo 0 (x: (N,) ou (N,k)).
    Colunas inteiramente NaN continuam NaN."""
    x = np.array(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() < 2:
            x[:, j] = np.nan
            continue
        x[:, j] = np.interp(t, t[ok], x[ok, j])
    return x.squeeze()


def uniform(t, x, dt):
    """Reamostra (t, x) numa grade uniforme de passo dt (s), preenchendo lacunas."""
    tg = np.arange(t[0], t[-1], dt)
    return tg, np.column_stack([np.interp(tg, t, finite_interp(t, x[:, j]))
                                for j in range(x.shape[1])]) if x.ndim == 2 \
        else np.interp(tg, t, finite_interp(t, x))


def fac_transform(t, B, R, bg_s):
    """Coordenadas alinhadas ao campo (FAC).
    t uniforme (s); B, R: (N,3) no MESMO sistema.
      par = ao longo do B de fundo; phi = azimutal (leste, b x r);
      rad = completa o sistema destro.
    Flutuação = sinal - média móvel (janela bg_s).
    Retorna dpar, dphi, drad, b_hat e B0."""
    dt = np.median(np.diff(t))
    w = max(int(bg_s / dt), 3)
    B0 = pd.DataFrame(B).rolling(w, center=True, min_periods=1).mean().values
    bh = B0 / np.linalg.norm(B0, axis=1, keepdims=True)
    ephi = np.cross(bh, R)
    ephi /= np.linalg.norm(ephi, axis=1, keepdims=True)
    erad = np.cross(ephi, bh)
    dB = B - B0
    return (np.einsum("ij,ij->i", dB, bh),
            np.einsum("ij,ij->i", dB, ephi),
            np.einsum("ij,ij->i", dB, erad), bh, B0)


def psd_spectrogram(t, x, win_s, step_s, fmin, fmax):
    """Espectrograma de PSD por janela deslizante (Hann, detrend linear).
    NaN são preenchidos; janelas com >30% de dado interpolado ficam mascaradas.
    Retorna (tempos, freqs na banda [fmin, fmax], S com shape (tempo, freq))."""
    dt = np.median(np.diff(t))
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        raise RuntimeError("psd_spectrogram: input is entirely NaN")
    x_f = np.interp(t, t[ok], x[ok]) if not ok.all() else x

    nper = int(win_s / dt)
    nover = nper - max(int(step_s / dt), 1)
    f, tt, S = signal.spectrogram(x_f, fs=1 / dt, window="hann", nperseg=nper,
                                  noverlap=nover, detrend="linear", scaling="density")

    # fração de amostras reais (não interpoladas) em cada janela
    step = nper - nover
    starts = np.arange(S.shape[-1]) * step
    good = np.array([ok[s:s + nper].mean() for s in starts])
    S[:, good < 0.7] = np.nan

    k = (f >= fmin) & (f <= fmax)
    times = T0n + pd.to_timedelta(t[0] + tt, unit="s")
    return times.values, f[k], S[k].T


def mean_field_lines(t_mag, Bmag_nT, mlat_rad):
    """Girofrequência eletrônica equatorial (mapeamento dipolar do |B| local)
    e girofrequências iônicas locais (H+, He+, O+), em Hz."""
    Beq = Bmag_nT * np.cos(mlat_rad) ** 6 / np.sqrt(1 + 3 * np.sin(mlat_rad) ** 2)
    fce_eq = 27.99 * Beq                      # Hz  (28 Hz/nT)
    fcH = 0.015232 * Bmag_nT                  # Hz  (H+ local)
    return fce_eq, fcH, fcH / 4.0, fcH / 16.0


def clim(Z, lo=2, hi=99):
    """Limites automáticos de colorbar: percentis lo-hi dos valores positivos."""
    z = Z[np.isfinite(Z) & (Z > 0)]
    return np.percentile(z, lo), np.percentile(z, hi)



# ============================================================================
# CARREGAMENTO DOS DADOS
# ============================================================================
def load_density():
    """Densidade eletrônica (EMFISIS L4). Retorna (tempo, n_e [cm^-3])."""
    d = fetch(DS["dens"], [V["dens"]])
    return tindex(d, V["dens"]).values, arr(d, V["dens"])


def load_mag1s():
    """Magnetômetro 1 s em GSE (fundo ULF) e SM (|B| e latitude magnética)."""
    g = fetch(DS["mag_gse"], [V["mag"], V["pos"]])
    s = fetch(DS["mag_sm"], [V["magnitude"], V["pos"]])
    return g, s


def ulf_panels(g):
    """Painéis (d) e (e). Retorna ((tB,fB,SB), (tE,fE,SE)):
    SB = PSD de dB_par; SE = PSD de dE_phi (ambos em FAC)."""
    tB = tindex(g, V["mag"]); ts = tsec(tB)
    B, R = arr(g, V["mag"]), arr(g, V["pos"])
    tu, B_u = uniform(ts, B, 1.0)
    _, R_u = uniform(ts, R, 1.0)
    dpar, dphi, _, _, _ = fac_transform(tu, B_u, R_u, ULF_BG_S)

    cE = fetch(DS["efw"], [V["efield"]])
    tE = tsec(tindex(cE, V["efield"])); E = arr(cE, V["efield"])
    print("E shape:", E.shape)
    print("finite per column:", np.isfinite(E).sum(axis=0))
    teu, E_u = uniform(tE, E, np.median(np.diff(tE)))

    # B de fundo e R nos tempos de E -> direção azimutal para E
    # (EFW é MGSE; tratado aqui como GSE -- rotação pequena em torno de X)
    Ri = np.column_stack([np.interp(teu, tu, R_u[:, j]) for j in range(3)])
    w = max(int(ULF_BG_S / 1.0), 3)
    B0 = pd.DataFrame(B_u).rolling(w, center=True, min_periods=1).mean().values
    B0i = np.column_stack([np.interp(teu, tu, B0[:, j]) for j in range(3)])
    bh = B0i / np.linalg.norm(B0i, axis=1, keepdims=True)

    # Reconstrói uma coluna de E totalmente NaN usando E . B = 0
    bad = ~np.isfinite(E_u).any(axis=0)
    if bad.sum() == 1:
        k = int(np.where(bad)[0][0])
        others = [i for i in range(3) if i != k]
        with np.errstate(divide="ignore", invalid="ignore"):
            Ek = -(E_u[:, others] * bh[:, others]).sum(axis=1) / bh[:, k]
        Ek[np.abs(bh[:, k]) < 0.2] = np.nan
        E_u[:, k] = Ek
    elif bad.sum() > 1:
        raise RuntimeError(f"E-field columns {np.where(bad)[0]} are entirely NaN")

    ephi = np.cross(bh, Ri)
    ephi /= np.linalg.norm(ephi, axis=1, keepdims=True)
    Ephi = np.einsum("ij,ij->i", E_u, ephi)
    print("Ephi finite fraction:", np.isfinite(Ephi).mean())

    fmin, fmax = [x * 1e-3 for x in ULF_FRANGE_MHZ]
    SB = psd_spectrogram(tu, dpar, ULF_WIN_S, ULF_STEP_S, fmin, fmax)
    SE = psd_spectrogram(teu, Ephi, ULF_WIN_S, ULF_STEP_S, fmin, fmax)
    return SB, SE


def wfr_freqs(w):
    """Frequências dos canais do WFR (Hz), com fallbacks porque o leitor xarray
    às vezes devolve NaN."""
    def valid(c):
        c = np.asarray(c, dtype=float).ravel()
        return c.size == 65 and np.isfinite(c).all() and c.max() > 1e3
    # 1) coordenada associada à dimensão de frequência de BuBu
    da = w[V["wfr_b"][0]]
    for name in da.dims[1:]:
        if name in da.coords and valid(da.coords[name].values):
            return np.asarray(da.coords[name].values, dtype=float)
    # 2) as próprias variáveis
    for name in (V["wfr_f"], "WFR_frequencies_Fixed"):
        if name in w:
            c = np.asarray(w[name].values, dtype=float)
            c = c.reshape(-1, c.shape[-1])[0] if c.ndim > 1 else c
            if valid(c):
                return c
    # 3) lê direto do arquivo CDF
    import os, tempfile, requests, cdflib
    status, res = cdas.get_data_file(DS["wfr"], [V["wfr_f"]], T0, T1)
    url = res["FileDescription"][0]["Name"]
    path = os.path.join(tempfile.gettempdir(), os.path.basename(url))
    with open(path, "wb") as fh:
        fh.write(requests.get(url, timeout=300).content)
    c = np.asarray(cdflib.CDF(path).varget(V["wfr_f"]), dtype=float)
    c = c.reshape(-1, c.shape[-1])[0] if c.ndim > 1 else c
    if not valid(c):
        raise RuntimeError("Could not obtain WFR frequencies")
    return c


def chorus_panels():
    """Painel (b). PSD total de B (soma BuBu+BvBv+BwBw) na banda CHORUS_FRANGE.
    Retorna (tempo, freq [Hz], PSD [nT^2/Hz])."""
    w = fetch(DS["wfr"], V["wfr_b"] + [V["wfr_f"]])
    t = tindex(w, V["wfr_b"][0]).values
    f = wfr_freqs(w)
    print("WFR freqs:", len(f), f[:3], f[-3:], "NaNs:", np.isnan(f).sum())
    Btot = sum(arr(w, v) for v in V["wfr_b"])                 # nT^2/Hz
    k = (f >= CHORUS_FRANGE[0]) & (f <= CHORUS_FRANGE[1])
    return t, f[k], Btot[:, k]


def remove_emic_line(f, S):
    """Remove linha instrumental espúria (frequência fixa) do espectrograma EMIC.

    f : frequências (Hz), shape (nf,)      S : PSD, shape (ntempo, nf)

    Método: o espectro mediano no tempo mostra uma linha instrumental como um pico
    estreito e persistente. Compara-se a mediana (em log) com o 'chão' local, estimado
    por filtro de mediana ao longo da frequência; bins que excedem o chão por mais de
    EMIC_LINE_FACTOR dentro de EMIC_LINE_SEARCH são marcados (mais EMIC_LINE_MANUAL).
    Os bins marcados são substituídos por interpolação linear em log(PSD) ao longo da
    frequência (ou NaN, se EMIC_LINE_MODE == "nan")."""
    import warnings
    from scipy.ndimage import median_filter, binary_dilation

    bad = np.zeros(f.size, dtype=bool)
    for lo, hi in EMIC_LINE_MANUAL:
        bad |= (f >= lo) & (f <= hi)

    if EMIC_LINE_AUTO:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(S, axis=0)
        lm = np.log10(np.where(med > 0, med, np.nan))
        okb = np.isfinite(lm)
        if okb.sum() > 5:
            idx = np.arange(f.size)
            lm_f = np.interp(idx, idx[okb], lm[okb])
            base = median_filter(lm_f, size=EMIC_LINE_BASEWIN, mode="nearest")
            excess = lm_f - base
            search = (f >= EMIC_LINE_SEARCH[0]) & (f <= EMIC_LINE_SEARCH[1])
            det = search & (excess > np.log10(EMIC_LINE_FACTOR))
            if det.any():
                print("EMIC: linha instrumental detectada em f (Hz) =",
                      np.round(f[det], 3), "| excesso (x chão) =",
                      np.round(10 ** excess[det], 1))
                det = binary_dilation(det, iterations=EMIC_LINE_PAD)
                bad |= det
            else:
                k = np.argmax(np.where(search, excess, -np.inf)) if search.any() else None
                if k is not None:
                    print(f"EMIC: nenhuma linha acima do limiar. Maior excesso em "
                          f"{f[k]:.3f} Hz = {10 ** excess[k]:.2f}x o chão "
                          f"(limiar {EMIC_LINE_FACTOR}x). Ajuste EMIC_LINE_FACTOR ou use "
                          f"EMIC_LINE_MANUAL.")

    if not bad.any():
        return S

    print(f"EMIC: removendo {bad.sum()} bin(s) de frequência: "
          f"{np.round(f[bad].min(), 3)}-{np.round(f[bad].max(), 3)} Hz "
          f"(modo {EMIC_LINE_MODE})")
    S = S.copy()
    if EMIC_LINE_MODE == "nan":
        S[:, bad] = np.nan
        return S

    good = ~bad
    fg = f[good]
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log10(S)
    for i in range(S.shape[0]):
        row = L[i, good]
        okr = np.isfinite(row)
        if okr.sum() < 2:
            S[i, bad] = np.nan
            continue
        S[i, bad] = 10 ** np.interp(f[bad], fg[okr], row[okr])
    return S


def emic_panel(g):
    """Painel (c). Magnetômetro de 64 Hz processado em blocos de EMIC_CHUNK_H horas
    (os arquivos são grandes). Retorna (tempo, freq [Hz], PSD)."""
    tg = tsec(tindex(g, V["mag"])); Rg = arr(g, V["pos"])
    edges = list(pd.date_range(T0n, T1n, freq=f"{EMIC_CHUNK_H}h"))
    if edges[-1] < T1n:
        edges.append(T1n)
    out_t, out_S = [], []
    psd = lambda x: psd_spectrogram(tu, x, EMIC_WIN_S, EMIC_STEP_S, *EMIC_FRANGE)
    for n, (a, b) in enumerate(zip(edges[:-1], edges[1:]), 1):
        print(f"EMIC bloco {n}/{len(edges) - 1}: {a} -> {b}")
        pad = pd.Timedelta(seconds=EMIC_BG_S)
        h = fetch(DS["mag_hr"], [V["mag"]],
                  (a - pad).strftime("%Y-%m-%dT%H:%M:%SZ"), (b + pad).strftime("%Y-%m-%dT%H:%M:%SZ"))
        t = tsec(tindex(h, V["mag"])); B = arr(h, V["mag"])
        ok = np.all(np.isfinite(B), axis=1)
        t, B = t[ok], B[ok]
        tu, Bu = uniform(t, B, 1 / 64.0)
        if EMIC_QUANTITY == "magnitude":
            Bm = np.linalg.norm(Bu, axis=1)
            Bm = Bm - pd.Series(Bm).rolling(int(EMIC_BG_S * 64), center=True,
                                            min_periods=1).mean().values
            tt, f, S = psd(Bm)
        else:
            Ri = np.column_stack([np.interp(tu, tg, Rg[:, j]) for j in range(3)])
            dpar, dphi, drad, _, _ = fac_transform(tu, Bu, Ri, EMIC_BG_S)
            tt, f, S = psd(dphi)
            S = S + psd(drad)[2]
            if EMIC_QUANTITY == "trace":
                S = S + psd(dpar)[2]
        m = (tt >= np.datetime64(a)) & (tt < np.datetime64(b))
        out_t.append(tt[m]); out_S.append(S[m])
    if not out_t:
        raise RuntimeError("No EMIC data segments; check T0/T1")
    S_all = np.vstack(out_S)
    if EMIC_LINE_FIX:
        S_all = remove_emic_line(f, S_all)
    return np.concatenate(out_t), f, S_all


def _axis_values(r, da, dim_index, var_name):
    """Eixo de coordenadas (energia ou pitch angle) para a dimensão `dim_index` de `da`.
    Tenta a coordenada da dimensão e depois a variável de mesmo nome.
    Se o eixo for 2-D (dependente do tempo), usa a mediana no tempo."""
    cands = []
    dim = da.dims[dim_index]
    if dim in da.coords:
        cands.append(da.coords[dim].values)
    if var_name in r:
        cands.append(r[var_name].values)
    n = da.shape[dim_index]
    for c in cands:
        c = np.array(c, dtype=float)
        c[np.abs(c) > 1e30] = np.nan
        if c.ndim > 1:
            if c.shape[-1] == n:
                c = np.nanmedian(c.reshape(-1, n), axis=0)
            else:
                c = c.ravel()
        if c.size == n and np.isfinite(c).any():
            return c
    raise RuntimeError(f"Could not obtain axis {var_name} (size {n})")


def _resolve_mageis_vars(ds_id):
    """Descobre os nomes de fluxo / energia / pitch angle que o CDAWeb realmente expõe.
    Prioridade para FEDU, FEDU_byA_atE, FEDU_byE_atA; exclui ERROR/plasmagram/movie
    (antes podia escolher FEDU_ERROR, a incerteza, como se fosse fluxo).
    Para usar o fluxo corrigido de contaminação, troque "FEDU_BYA_ATE" por
    "FEDU_CORR_BYA_ATE" na lista de prioridade e remova "CORR" de `bad`."""
    names = [v["Name"] for v in cdas.get_variables(ds_id)]
    print("MagEIS variables in CDAWeb:", names)
    up = {n: n.upper() for n in names}
    bad = ("DELTA", "LABL", "360", "CORR", "SQRT", "UNBINNED",
           "ERROR", "PLASMAGRAM", "MOVIE")

    def pick(must, avoid=()):
        c = [n for n in names if all(m in up[n] for m in must)
             and not any(a in up[n] for a in tuple(bad) + tuple(avoid))]
        return min(c, key=len) if c else None

    flux = None
    for cand in ("FEDU", "FEDU_BYA_ATE", "FEDU_BYE_ATA"):
        flux = next((n for n in names if up[n] == cand), None)
        if flux:
            break
    if flux is None:
        flux = pick(("FEDU",), ("ENERGY", "ALPHA", "PA_"))
    en = pick(("FEDU", "ENERGY"))
    al = pick(("FEDU", "ALPHA")) or pick(("FEDU", "PA"))
    if flux is None:
        raise RuntimeError(f"No electron flux variable (FEDU) found in {ds_id}. See list above.")
    print(f"MagEIS variables used: flux={flux}, energy={en}, alpha={al}")
    return flux, en, al


def _is_pitch_axis(c):
    """True se os valores parecem um eixo de pitch angle (graus, dentro de 0-180)."""
    c = np.asarray(c, dtype=float)
    c = c[np.isfinite(c) & (np.abs(c) < 1e30)]
    return c.size > 2 and c.min() >= -1 and c.max() <= 181


def mageis_panel():
    """Painel (a). Fluxo MagEIS L3 no canal mais próximo de FLUX_ENERGY_MEV vs pitch angle.
    Retorna tempo, pitch angle (graus), fluxo (cm^-2 s^-1 sr^-1 keV^-1) e energia usada (MeV).

    Os eixos de energia e pitch angle são identificados por nome e, se falhar, pelos
    VALORES (pitch angle em [0,180]); o eixo de energia é ordenado de forma crescente
    junto com a fatia de fluxo; e é impresso um diagnóstico físico (fluxo a ~90° vs.
    bordas) para validar o resultado."""
    vflux, ven, val = _resolve_mageis_vars(DS["mageis"])
    extra = [v for v in (ven, val) if v]
    try:
        r = fetch(DS["mageis"], [vflux] + extra)
    except RuntimeError:
        r = fetch(DS["mageis"], [vflux])          # tenta de novo só com a variável de fluxo
    da = r[vflux]
    print("MagEIS flux dims (as read):", da.dims, "shape:", da.shape)

    tdim = da.dims[0]
    others = [d for d in da.dims if d != tdim]
    if len(others) != 2:
        raise RuntimeError(f"Expected 3-D FEDU (time, energy, pitch angle), got dims {da.dims}")

    # --- identifica qual dimensão é pitch angle: por nome, depois por valores, depois por tamanho ---
    al_dim = next((d for d in others if "ALPHA" in d.upper() or "PA" in d.upper().split("_")), None)
    en_dim = next((d for d in others if "ENERGY" in d.upper()), None)
    if al_dim is None or en_dim is None:
        cand_pa = []
        for d in others:
            i = list(da.dims).index(d)
            try:
                c = _axis_values(r, da, i, d)
            except RuntimeError:
                c = None
            if c is not None and _is_pitch_axis(c):
                cand_pa.append(d)
        if len(cand_pa) == 1:
            al_dim = cand_pa[0]
            en_dim = next(d for d in others if d != al_dim)
        else:
            # último recurso: o menor eixo é o pitch angle (MagEIS L3: ~11-18 PA, ~25 energias)
            al_dim, en_dim = sorted(others, key=lambda d: da.sizes[d])
    da = da.transpose(tdim, en_dim, al_dim)
    print("MagEIS flux dims (used):", da.dims, "shape:", da.shape)

    t = tindex(r, vflux).values
    F = np.asarray(da.values, dtype=float)
    F[np.abs(F) > 1e30] = np.nan
    F[F <= 0] = np.nan
    en_raw = _axis_values(r, da, 1, ven or en_dim)
    al = _axis_values(r, da, 2, val or al_dim)

    en = en_raw / 1000.0 if np.nanmax(en_raw) > 100 else en_raw        # keV -> MeV

    # --- garante eixo de energia em ordem crescente (fatia reordenada junto) ---
    okE = np.isfinite(en)
    idxE = np.where(okE)[0]
    idxE = idxE[np.argsort(en[idxE])]
    en = en[idxE]
    F = F[:, idxE, :]
    print("MagEIS energies (MeV):", np.round(en, 3))
    print("MagEIS pitch angles:", al)

    ie = int(np.nanargmin(np.abs(en - FLUX_ENERGY_MEV)))
    print(f"MagEIS channel used: index {ie}, {en[ie]:.3f} MeV "
          f"(requested {FLUX_ENERGY_MEV} MeV, diff {abs(en[ie] - FLUX_ENERGY_MEV):.3f} MeV)")

    ok = np.isfinite(al)
    order = np.argsort(al[ok])
    alpha = al[ok][order]
    Z = F[:, ie, :][:, ok][:, order]

    # --- diagnóstico: fluxo mediano perto de 90° vs. bordas (típico: pancake => 90° > bordas) ---
    near90 = np.abs(alpha - 90) <= 20
    edges = (alpha <= 40) | (alpha >= 140)
    if near90.any() and edges.any() and np.isfinite(Z).any():
        f90 = np.nanmedian(Z[:, near90]); fed = np.nanmedian(Z[:, edges])
        print(f"PAD check: mediana fluxo ~90° = {f90:.3g} | bordas (<=40°, >=140°) = {fed:.3g}"
              f" -> {'pancake/OK' if f90 >= fed else 'ATENCAO: bordas > 90° (butterfly ou eixo/canal errado)'}")

    return t, alpha, Z, en[ie]


# ============================================================================
# PLOTAGEM
# ============================================================================
def pcm(ax, cax, t, y, Z, label, cmap="jet", logy=False, norm=None, ylab=None, vlim=None):
    """Desenha um espectrograma com colorbar logarítmica retangular.

    ax, cax : eixo do painel e eixo da colorbar
    t, y, Z : tempo, eixo y (freq ou pitch angle) e matriz (tempo, y)
    label   : rótulo da colorbar
    vlim    : (vmin, vmax) da colorbar  <-- vem dos *_VLIM do CONFIG.
              Se None, usa percentis 2-99 dos dados (clim).
    logy    : True para eixo y logarítmico
    ylab    : rótulo do eixo y
    O limite do eixo y NÃO é definido aqui: é feito em main() com ax.set_ylim(*XXX_YLIM).
    A colorbar usa extend="neither" (sem pontas triangulares). Valores fora de
    vlim continuam sendo pintados com a cor da extremidade correspondente.
    """
    if norm is None:
        vmin, vmax = vlim if vlim is not None else clim(Z)
        norm = LogNorm(vmin, vmax)
    im = ax.pcolormesh(t, y, Z.T, norm=norm, cmap=cmap, shading="nearest", rasterized=True)
    cb = plt.colorbar(im, cax=cax, extend="neither")
    cb.set_label(label, fontsize=FS - 2, rotation=270, va="bottom")
    cb.ax.tick_params(labelsize=FS - 3)
    off = mtransforms.ScaledTranslation(COLOFF / 72, 0, cb.ax.figure.dpi_scale_trans)
    cb.ax.yaxis.set_label_coords(1.0, 0.5, transform=cb.ax.transAxes + off)
    if logy: ax.set_yscale("log")
    ax.set_ylabel(ylab)


def load_position():
    """L* e MLT do arquivo REPT L3. Retorna (tempo, L*, MLT)."""
    p = fetch(DS["rept"], ["L_star", "MLT"])
    t = tindex(p, "L_star").values
    Ls, mlt = arr(p, "L_star"), arr(p, "MLT")
    if Ls.ndim > 1:                                   # um valor por pitch angle -> pega ~90 graus
        da = p["L_star"]
        axv = np.asarray(da.coords[da.dims[1]].values, dtype=float)
        j = int(np.nanargmin(np.abs(axv - 90))) if axv.size == Ls.shape[1] else 0
        Ls = Ls[:, j]
    print("L* range:", np.nanmin(Ls), np.nanmax(Ls), " MLT range:", np.nanmin(mlt), np.nanmax(mlt))
    return t, Ls, mlt


def add_position_axis(axb, t_pos, Lstar, mlt, date_label):
    """Rótulos do eixo x do último painel: HH:MM / L* / MLT, com os nomes das linhas à esquerda."""
    tnum = mdates.date2num(t_pos)
    ok = np.isfinite(Lstar) & np.isfinite(mlt) & (Lstar > 0)
    tnum, Ls = tnum[ok], Lstar[ok]
    ang = np.unwrap(mlt[ok] * np.pi / 12)

    def fmt(x, pos=None):
        L = np.interp(x, tnum, Ls)
        m = (np.interp(x, tnum, ang) * 12 / np.pi) % 24
        return f"{mdates.num2date(x).strftime('%H:%M')}\n{L:.1f}\n{m:.1f}"

    fs = FS - 2
    axb.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    axb.tick_params(axis="x", labelsize=fs)
    for i, name in enumerate(("UT", "L*", "MLT")):
        axb.annotate(name, xy=(LABX, 0), xycoords="axes fraction",
                     xytext=(0, -(7 + i * 1.25 * fs)), textcoords="offset points",
                     ha="right", va="top", fontsize=fs)
    axb.set_xlabel(date_label, labelpad=8 * FS / 9 + 22)


def place_colorbar_axes(ax, cx):
    """Posiciona a colorbar de cada painel a CB_GAP (ou CB_GAP_OVERRIDE[i]) da borda
    direita do painel, em fração da largura da figura, mantendo largura e altura.

    A gridspec (wspace grande) deixa as colorbars afastadas; aqui cada uma é reposicionada.
    O painel (b) usa um valor maior (CB_GAP_OVERRIDE) por causa do eixo y direito da
    densidade. O tamanho e a posição dos painéis NÃO mudam."""
    for i, (a, c) in enumerate(zip(ax, cx)):
        gap = CB_GAP_OVERRIDE.get(i, CB_GAP)
        pa, pc = a.get_position(), c.get_position()
        c.set_position([pa.x1 + gap, pc.y0, pc.width, pc.height])


def main():
    # ---- carrega todos os dados ----
    dens_t, dens = load_density()
    g, s = load_mag1s()
    (tB, fB, SB), (tE, fE, SE) = ulf_panels(g)
    tc, fc, Sc = chorus_panels()
    te, fe, Se = emic_panel(g)
    tr, alpha, flux, en_used = mageis_panel()
    tp, Lstar, mlt = load_position()

    # grandezas de campo para as linhas sobrepostas (magnetômetro SM 1 s)
    tm = tindex(s, V["magnitude"]).values
    Bmag = arr(s, V["magnitude"]); pos = arr(s, V["pos"])
    mlat = np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1))
    fce_eq, fH, fHe, fO = mean_field_lines(tm, Bmag, mlat)

    # ---- layout: NP painéis + coluna estreita para as colorbars ----
    NP = 5
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(NP, 2, width_ratios=[1, 0.015], hspace=0.12, wspace=0.22)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(NP)]   # eixos dos painéis
    cx = [fig.add_subplot(gs[i, 1]) for i in range(NP)]   # eixos das colorbars
    for a in ax[1:]: a.sharex(ax[0])
    place_colorbar_axes(ax, cx)                           # posiciona as colorbars

    # ------------------------------------------------------------------
    # (a) MagEIS PAD
    #     colorbar: FLUX_VLIM   |   eixo y: FLUX_YLIM, FLUX_YTICKS
    # ------------------------------------------------------------------
    pcm(ax[0], cx[0], tr, alpha, flux,
        f"MagEIS flux {en_used:.2f} MeV\n(cm$^{{-2}}$s$^{{-1}}$sr$^{{-1}}$keV$^{{-1}}$)",
        ylab="Pitch angle (°)", vlim=FLUX_VLIM)
    ax[0].set_ylim(*FLUX_YLIM)
    ax[0].set_yticks(FLUX_YTICKS)

    # ------------------------------------------------------------------
    # (b) chorus + 0.5 fce, 0.1 fce + densidade (eixo direito)
    #     colorbar: CHORUS_VLIM   |   eixo y esq.: CHORUS_YLIM   |   eixo y dir.: DENS_YLIM
    # ------------------------------------------------------------------
    pcm(ax[1], cx[1], tc, fc, Sc, "$B$ (nT$^2$/Hz)", logy=True,
        ylab="f (Hz)", vlim=CHORUS_VLIM)
    l1, = ax[1].plot(tm, 0.5 * fce_eq, c="white",   lw=1.5, label="0.5 $f_{ce}$")
    l2, = ax[1].plot(tm, 0.1 * fce_eq, c="red", lw=1.5, label="0.1 $f_{ce}$")
    ax[1].set_ylim(*CHORUS_YLIM)

    axn = ax[1].twinx()
    l3, = axn.semilogy(dens_t, dens, c="k", lw=DENS_LW, label="$n_e$")
    axn.set_ylim(*DENS_YLIM)
    axn.set_ylabel("$n_e$ (cm$^{-3}$)", fontsize=DENS_LABEL_FS)        # fonte reduzida
    axn.tick_params(axis="y", which="both", labelsize=DENS_TICK_FS)     # fonte reduzida
    axn.legend(handles=[l1, l2, l3], loc="upper right", fontsize=10,
               facecolor="white", framealpha=0.5, labelcolor="black", ncol=3)

    # ------------------------------------------------------------------
    # (c) EMIC (eixo de frequência em escala log)
    #     colorbar: EMIC_VLIM   |   eixo y: EMIC_YLIM (mínimo > 0)
    # ------------------------------------------------------------------
    pcm(ax[2], cx[2], te, fe, Se, EMIC_LABELS[EMIC_QUANTITY], logy=True,
        ylab="f (Hz)", vlim=EMIC_VLIM)
    for y, c, lab in ((fH,  "gray",     "$f_{cH^+}$"),
                      (fHe, "purple",  "$f_{cHe^+}$"),
                      (fO,  "magenta", "$f_{cO^+}$")):
        ax[2].plot(tm, y, c=c, lw=1.5, label=lab)
    ax[2].set_ylim(*EMIC_YLIM)
    ax[2].legend(loc="upper right", fontsize=10, facecolor="white",
                 framealpha=0.5, labelcolor="black", ncol=3)

    # ------------------------------------------------------------------
    # (d) ULF compressional   colorbar: ULF_B_VLIM   |   eixo y: ULF_YLIM
    # (e) ULF poloidal        colorbar: ULF_E_VLIM   |   eixo y: ULF_YLIM
    # ------------------------------------------------------------------
    pcm(ax[3], cx[3], tB, fB, SB, "$\\delta B_\\parallel$ (nT$^2$/Hz)",
        ylab="f (Hz)", vlim=ULF_B_VLIM)
    pcm(ax[4], cx[4], tE, fE, SE, "$\\delta E_\\phi$ (mV$^2$/m$^2$/Hz)",
        ylab="f (Hz)", vlim=ULF_E_VLIM)
    for a in (ax[3], ax[4]):
        a.set_ylim(*ULF_YLIM)

    # ---- letras dos painéis, limites de x compartilhados, alinhamento dos rótulos ----
    letters = "abcde" if PROBE.lower() == "a" else "fghij"
    for i, a in enumerate(ax):
        a.text(0.01, 0.92, f"({letters[i]})", transform=a.transAxes, fontweight="bold",
               va="top", bbox=dict(fc="w", alpha=.7, ec="none"))
        a.set_xlim(np.datetime64(T0n), np.datetime64(T1n))
        a.yaxis.set_label_coords(LABX, 0.5)
        if i < NP - 1: plt.setp(a.get_xticklabels(), visible=False)
    ax[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))

    # ---- eixo inferior: UT / L* / MLT ----
    fmt_t = lambda s: pd.Timestamp(s).strftime("%Y-%m-%d %H:%M")
    bottom_label = f"VAP-{P}, {fmt_t(T0)} UT to {fmt_t(T1)} UT"
    add_position_axis(ax[-1], tp, Lstar, mlt, bottom_label)

    # ---- salva ----
    fmt_f = lambda s: pd.Timestamp(s).strftime("%Y%m%d_%H%M")
    fname = f"rbsp_multipanel_{PROBE}_{fmt_f(T0)}_{fmt_f(T1)}.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / fname, dpi=200, bbox_inches="tight")
    print("saved", fname)


if __name__ == "__main__":
    inspect() if "--inspect" in sys.argv else main()
# %%

