#%%
"""
Van Allen Probes multi-panel storm plot
 (a) SYM-H (OMNI)            (b) electron density (EMFISIS L4)
 (c) dB_par PSD (ULF, FAC)   (d) dE_phi PSD (ULF poloidal, FAC)
 (e) chorus PSD + fce lines  (f) chorus WNA + fce lines
 (g) EMIC PSD + ion gyrofreq (h) REPT 2 MeV electron pitch-angle distribution

Panel letters: probe A -> a)..h) ; probe B -> i)..p)

Data come from NASA CDAWeb. Run `python rbsp_multipanel.py --inspect` to list the
variables that CDAWeb offers in each dataset.
"""
#%%
import sys

import matplotlib.pyplot as plt
import numpy as np

from solarwind_tools.config import FIGURES_DIR
from solarwind_tools.plotting import (
    add_position_axis, finish_panels, set_font_size, spectrogram_panel,
)
from solarwind_tools.rbsp import RbspEvent
from solarwind_tools.signals import break_at_gaps, gyrofrequencies, mask_near_earth

#%%
# ----------------------------------------------------------------- CONFIG
PROBE = "B"                                   # 'a' or 'b'
START, STOP = "2013-10-02T10:00:00Z", "2013-10-03T04:00:00Z"

FS = 14         # base font size: raise or lower this one number to rescale everything
LABX = -0.09    # x position (axes fraction) of the right edge of the y labels and of UT / L* / MLT

ULF_WIN_S, ULF_STEP_S = 1200, 300      # spectrogram window / step (s)
ULF_BG_S = 3600                        # running-mean window defining the background field (s)
ULF_FRANGE_MHZ = (1.0, 30.0)
EMIC_WIN_S, EMIC_STEP_S = 30, 15
EMIC_BG_S = 120
EMIC_FRANGE = (0.3, 6.0)               # Hz
EMIC_QUANTITY = "magnitude"            # "magnitude" | "trace" | "perp"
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


#%%
def main():
    set_font_size(FS)
    event = RbspEvent(PROBE, START, STOP)

    symh_t, symh = event.symh()
    dens_t, dens = event.density()
    mag = event.magnetic_field()
    (tB, fB, SB), (tE, fE, SE) = event.ulf_spectrograms(
        mag, ULF_FRANGE_MHZ, ULF_WIN_S, ULF_STEP_S, ULF_BG_S)
    # all 65 channels, so that the band applies equally to the PSD and to the WNA
    tc, f, Sc = event.chorus_psd((0, np.inf))
    tn, wna = event.wave_normal_angle(PLANARITY_MIN)
    band = (f >= CHORUS_FRANGE[0]) & (f <= CHORUS_FRANGE[1])
    te, fe, Se = event.emic_spectrogram(
        mag, EMIC_FRANGE, EMIC_WIN_S, EMIC_STEP_S, EMIC_BG_S, EMIC_QUANTITY,
        chunk_hours=None)
    tr, alpha, flux, energy = event.pitch_angle_distribution("rept", REPT_ENERGY_MEV)
    print(f"REPT channel used: {energy:.2f} MeV")
    tp, L_star, mlt = event.position()

    # gyrofrequencies for the overlay lines (from the 1 s SM magnetometer)
    tm, B, latitude, pos = event.field_and_latitude()
    fce_eq, fH, fHe, fO = gyrofrequencies(B, latitude)

    # density: no interpolation across gaps / perigee
    if DENS_RMIN_RE is not None:
        dens = mask_near_earth(dens_t, dens, tm, pos, DENS_RMIN_RE)
    dens_t, dens = break_at_gaps(dens_t, dens, DENS_GAP_S)

    fig = plt.figure(figsize=(11, 17))
    gs = fig.add_gridspec(8, 2, width_ratios=[1, 0.015], hspace=0.12, wspace=0.02)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(8)]
    cx = [fig.add_subplot(gs[i, 1]) for i in range(8)]
    for a in ax[1:]:
        a.sharex(ax[0])

    def panel(i, t, y, Z, label, ylabel="f (Hz)", **options):
        spectrogram_panel(ax[i], cx[i], t, y, Z, label, ylabel=ylabel,
                          font_size=FS, extend="both", **options)

    # (a) SYM-H
    ax[0].plot(symh_t, symh, "k", lw=1)
    ax[0].axhline(0, c="gray", lw=.5)
    ax[0].set_ylabel("SYM-H (nT)")
    cx[0].axis("off")

    # (b) density -- line is broken where there is no data (perigee)
    ax[1].semilogy(dens_t, dens, "k", lw=.8)
    ax[1].set_ylim(1, 5e4)
    ax[1].set_ylabel("$n_e$ (cm$^{-3}$)")
    cx[1].axis("off")

    # (c), (d) ULF
    panel(2, tB, fB, SB, "$\\delta B_\\parallel$ (nT$^2$/Hz)", limits=(1e-1, 1e4))
    panel(3, tE, fE, SE, "$\\delta E_\\phi$ (mV$^2$/m$^2$/Hz)", limits=(1e-1, 1e4))
    for a in (ax[2], ax[3]):
        a.set_ylim(0.004, 0.020)

    # (e), (f) chorus
    panel(4, tc, f[band], Sc[:, band], "$B$ (nT$^2$/Hz)", log_y=True, limits=(1e-9, 1e-3))
    panel(5, tn, f[band], wna[:, band], "WNA (deg)", log_y=True, norm=plt.Normalize(0, 90))
    legend = dict(loc="upper right", fontsize=10, facecolor="white",
                  framealpha=0.9, labelcolor="black")
    for a in (ax[4], ax[5]):
        a.plot(tm, fce_eq, c="purple", lw=2.5, label="1 $f_{ce}$ (Hz)")
        a.plot(tm, 0.5 * fce_eq, c="grey", lw=2.5, label="0.5 $f_{ce}$ (Hz)")
        a.set_ylim(1e1, 1e4)
        a.legend(**legend)

    # (g) EMIC
    panel(6, te, fe, Se, EMIC_LABELS[EMIC_QUANTITY], log_y=True, limits=(1e-4, 1e2))
    for y, c, label in ((fH,  "red",     "$f_{cH^+}$ (Hz)"),
                        (fHe, "yellow",  "$f_{cHe^+}$ (Hz)"),
                        (fO,  "magenta", "$f_{cO^+}$ (Hz)")):
        ax[6].plot(tm, y, c=c, lw=2.5, label=label)
    ax[6].set_ylim(*EMIC_FRANGE)
    ax[6].legend(**legend)

    # (h) REPT pitch-angle distribution
    panel(7, tr, alpha, flux,
          f"Flux {energy:.2f} MeV\n(cm$^{{-2}}$s$^{{-1}}$sr$^{{-1}}$MeV$^{{-1}}$)",
          ylabel="Pitch angle (°)", limits=(1e1, 1e5))
    ax[7].set_ylim(0, 180)
    ax[7].set_yticks([0, 90, 180])

    letters = "abcdefgh" if event.probe == "A" else "ijklmnop"
    finish_panels(ax, letters, event.start, event.stop, LABX)
    title = f"VAP-{event.probe}, {event.start:%Y-%m-%d %H:%M} UT to {event.stop:%Y-%m-%d %H:%M} UT"
    add_position_axis(ax[-1], tp, L_star, mlt, title, font_size=FS, label_x=LABX)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"rbsp_multipanel_{PROBE}_{event.start:%Y%m%d_%H%M}_{event.stop:%Y%m%d_%H%M}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        RbspEvent(PROBE, START, STOP).list_variables()
    else:
        main()
