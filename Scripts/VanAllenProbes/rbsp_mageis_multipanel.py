#%%
"""
Van Allen Probes - figura multipainel de tempestade (artigo Lígia)
===================================================================

Painéis (de cima para baixo):
 (a) distribuição de pitch angle de elétrons de 2.1 MeV  (MagEIS L3)
 (b) PSD de chorus + linhas 0.5 fce e 0.1 fce + densidade eletrônica (eixo direito)
 (c) PSD de EMIC (eixo de frequência LOG) + girofrequências de H+, He+, O+
     (linha instrumental espúria entre 1 e 2 Hz removida, ver EMIC_LINE_*)
 (d) ULF modo compressional (PSD de dB_par, coordenadas FAC)
 (e) ULF modo poloidal     (PSD de dE_phi,  coordenadas FAC)
Eixo x: UT / L* / MLT

Dados: NASA CDAWeb. Rode `python rbsp_mageis_multipanel.py --inspect` para listar as
variáveis que o CDAWeb expõe em cada dataset.

ONDE AJUSTAR O QUÊ: os limites de eixo y e de colorbar estão na seção 3 do CONFIG.

 Painel | Limites da colorbar (cor)   | Limites do eixo y
 -------+-----------------------------+----------------------------------------
 (a)    | FLUX_VLIM                   | FLUX_YLIM  (+ FLUX_YTICKS)
 (b)    | CHORUS_VLIM                 | CHORUS_YLIM  (eixo esq.) / DENS_YLIM (dir.)
 (c)    | EMIC_VLIM                   | EMIC_YLIM  (escala log: mínimo > 0)
 (d)    | ULF_B_VLIM                  | ULF_YLIM  (compartilhado com (e))
 (e)    | ULF_E_VLIM                  | ULF_YLIM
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
from solarwind_tools.signals import find_spectral_line, gyrofrequencies, interpolate_bins

# ============================================================================
# 1) EVENTO
# ============================================================================
PROBE = "b"                                   # 'a' ou 'b'
START, STOP = "2014-11-14T23:00:00Z", "2014-11-16T08:20:00Z"   # intervalo (UT)

# ============================================================================
# 2) ESTILO DA FIGURA
# ============================================================================
FS = 14         # tamanho base da fonte: mude só este número para reescalar tudo
LABX = -0.09    # posição x (fração do eixo) da borda direita dos rótulos do eixo y
                # e dos nomes UT / L* / MLT. Mais negativo = mais afastado.
COLOFF = 42     # distância (pontos) entre a colorbar e o rótulo dela

# Distância entre o painel e a colorbar, em fração da largura da figura.
CB_GAP = 0.018
CB_GAP_OVERRIDE = {1: 0.066}    # exceções por painel (0 = a, 1 = b, ...): o painel (b)
                                # precisa de espaço para o eixo y direito (densidade)

DENS_LABEL_FS = FS - 3          # fonte do rótulo do eixo da densidade
DENS_TICK_FS = FS - 5           # fonte dos números do eixo da densidade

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


def remove_emic_line(f, S):
    """Remove a linha instrumental (frequência fixa) do espectrograma EMIC."""
    bad = np.zeros(f.size, dtype=bool)
    for low, high in EMIC_LINE_MANUAL:
        bad |= (f >= low) & (f <= high)
    if EMIC_LINE_AUTO:
        bad |= find_spectral_line(f, S, EMIC_LINE_SEARCH, EMIC_LINE_FACTOR,
                                  EMIC_LINE_BASEWIN, EMIC_LINE_PAD)
    if not bad.any():
        print("EMIC: nenhuma linha instrumental detectada")
        return S
    print(f"EMIC: removendo {bad.sum()} bin(s) entre {f[bad].min():.3f} e {f[bad].max():.3f} Hz")
    if EMIC_LINE_MODE == "nan":
        return np.where(bad, np.nan, S)
    return interpolate_bins(f, S, bad)


def main():
    # ---- carrega todos os dados ----
    set_font_size(FS)
    event = RbspEvent(PROBE, START, STOP)
    dens_t, dens = event.density()
    mag = event.magnetic_field()
    (tB, fB, SB), (tE, fE, SE) = event.ulf_spectrograms(
        mag, ULF_FRANGE_MHZ, ULF_WIN_S, ULF_STEP_S, ULF_BG_S)
    tc, fc, Sc = event.chorus_psd(CHORUS_FRANGE)
    te, fe, Se = event.emic_spectrogram(
        mag, EMIC_FRANGE, EMIC_WIN_S, EMIC_STEP_S, EMIC_BG_S, EMIC_QUANTITY, EMIC_CHUNK_H)
    if EMIC_LINE_FIX:
        Se = remove_emic_line(fe, Se)
    tr, alpha, flux, energy = event.pitch_angle_distribution("mageis", FLUX_ENERGY_MEV)
    print(f"Canal MagEIS usado: {energy:.3f} MeV (pedido: {FLUX_ENERGY_MEV} MeV)")
    tp, L_star, mlt = event.position()

    # girofrequências para as linhas sobrepostas (magnetômetro SM 1 s)
    tm, B, latitude, _ = event.field_and_latitude()
    fce_eq, fH, fHe, fO = gyrofrequencies(B, latitude)

    # ---- layout: painéis + coluna estreita para as colorbars ----
    n_panels = 5
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(n_panels, 2, width_ratios=[1, 0.015], hspace=0.12, wspace=0.22)
    ax = [fig.add_subplot(gs[i, 0]) for i in range(n_panels)]
    cx = [fig.add_subplot(gs[i, 1]) for i in range(n_panels)]
    for a in ax[1:]:
        a.sharex(ax[0])
    for i, (a, c) in enumerate(zip(ax, cx)):
        box = c.get_position()
        left = a.get_position().x1 + CB_GAP_OVERRIDE.get(i, CB_GAP)
        c.set_position([left, box.y0, box.width, box.height])

    def panel(i, t, y, Z, label, ylabel="f (Hz)", **options):
        spectrogram_panel(ax[i], cx[i], t, y, Z, label, ylabel=ylabel,
                          font_size=FS, label_offset=COLOFF, **options)

    # (a) distribuição de pitch angle
    panel(0, tr, alpha, flux,
          f"MagEIS flux {energy:.2f} MeV\n(cm$^{{-2}}$s$^{{-1}}$sr$^{{-1}}$keV$^{{-1}}$)",
          ylabel="Pitch angle (°)", limits=FLUX_VLIM)
    ax[0].set_ylim(*FLUX_YLIM)
    ax[0].set_yticks(FLUX_YTICKS)

    # (b) chorus + 0.5 fce, 0.1 fce + densidade (eixo direito)
    panel(1, tc, fc, Sc, "$B$ (nT$^2$/Hz)", log_y=True, limits=CHORUS_VLIM)
    l1, = ax[1].plot(tm, 0.5 * fce_eq, c="white", lw=1.5, label="0.5 $f_{ce}$")
    l2, = ax[1].plot(tm, 0.1 * fce_eq, c="red", lw=1.5, label="0.1 $f_{ce}$")
    ax[1].set_ylim(*CHORUS_YLIM)

    legend = dict(loc="upper right", fontsize=10, facecolor="white",
                  framealpha=0.5, labelcolor="black", ncol=3)
    axn = ax[1].twinx()
    l3, = axn.semilogy(dens_t, dens, c="k", lw=DENS_LW, label="$n_e$")
    axn.set_ylim(*DENS_YLIM)
    axn.set_ylabel("$n_e$ (cm$^{-3}$)", fontsize=DENS_LABEL_FS)
    axn.tick_params(axis="y", which="both", labelsize=DENS_TICK_FS)
    axn.legend(handles=[l1, l2, l3], **legend)

    # (c) EMIC
    panel(2, te, fe, Se, EMIC_LABELS[EMIC_QUANTITY], log_y=True, limits=EMIC_VLIM)
    for y, c, label in ((fH,  "gray",    "$f_{cH^+}$"),
                        (fHe, "purple",  "$f_{cHe^+}$"),
                        (fO,  "magenta", "$f_{cO^+}$")):
        ax[2].plot(tm, y, c=c, lw=1.5, label=label)
    ax[2].set_ylim(*EMIC_YLIM)
    ax[2].legend(**legend)

    # (d) ULF compressional e (e) ULF poloidal
    panel(3, tB, fB, SB, "$\\delta B_\\parallel$ (nT$^2$/Hz)", limits=ULF_B_VLIM)
    panel(4, tE, fE, SE, "$\\delta E_\\phi$ (mV$^2$/m$^2$/Hz)", limits=ULF_E_VLIM)
    for a in (ax[3], ax[4]):
        a.set_ylim(*ULF_YLIM)

    letters = "abcde" if event.probe == "A" else "fghij"
    finish_panels(ax, letters, event.start, event.stop, LABX)
    title = f"VAP-{event.probe}, {event.start:%Y-%m-%d %H:%M} UT to {event.stop:%Y-%m-%d %H:%M} UT"
    add_position_axis(ax[-1], tp, L_star, mlt, title, font_size=FS, label_x=LABX)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = (FIGURES_DIR /
            f"rbsp_mageis_multipanel_{PROBE}_{event.start:%Y%m%d_%H%M}_{event.stop:%Y%m%d_%H%M}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        RbspEvent(PROBE, START, STOP).list_variables()
    else:
        main()
