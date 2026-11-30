"""
*PLOTS DE INJEÇÃO USANDO A SONDA VAP-A*

Dados em CDF baixados de:
https://cdaweb.gsfc.nasa.gov/

Instrumentos: HOPE e MAGEIS
"""

# %% ---------------------------- IMPORTS ----------------------------
import os
import re
import datetime as dt
import cdflib
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import missingno as msno
import pandas as pd
from scipy.ndimage import gaussian_filter1d


# %% ---------------------------- 1. INTERVALO DE TEMPO --------------
start_time = dt.datetime(2013, 10, 2, 0, 0)
end_time   = dt.datetime(2013, 10, 3, 0, 0)


# intervalo para plot (use datetime.datetime — vamos usar esse para máscara)
start_plot_dt = dt.datetime(2013, 10, 2, 21, 0)
end_plot_dt   = dt.datetime(2013, 10, 3, 0, 0)


# %% ---------------------------- 2. CAMINHO -------------------------
caminho_vapA_HOPE = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_A\VAP_A_HOPE'
caminho_vapA_MAGEIS = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_A\VAP_A_MAGEIS'
outdir_figs = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(outdir_figs, exist_ok=True)


# %% ---------------------------- 3. FUNÇÃO PARA LISTAR E FILTRAR ARQUIVOS ----------
def listar_arquivos(caminho, start_time, end_time):
    arquivos = sorted([f for f in os.listdir(caminho) if f.endswith('.cdf')])

    def extrair_data(nome_arquivo):
        m = re.search(r'(\d{8})', nome_arquivo)
        if m:
            return dt.datetime.strptime(m.group(1), '%Y%m%d')
        return None

    arquivos_filtrados = []
    for f in arquivos:
        data_f = extrair_data(f)
        if data_f and start_time.date() <= data_f.date() <= end_time.date():
            arquivos_filtrados.append(f)
    return arquivos_filtrados

arquivos_vapA_HOPE = listar_arquivos(caminho_vapA_HOPE, start_time, end_time)
arquivos_vapA_MAGEIS = listar_arquivos(caminho_vapA_MAGEIS, start_time, end_time)

print(f"VAP-A HOPE: {len(arquivos_vapA_HOPE)} arquivos")
print(f"VAP-A MAGEIS: {len(arquivos_vapA_MAGEIS)} arquivos")

# Guardar checagem básica
if len(arquivos_vapA_HOPE) == 0:
    raise FileNotFoundError(f"Nenhum arquivo HOPE em {caminho_vapA_HOPE} para o intervalo.")
if len(arquivos_vapA_MAGEIS) == 0:
    raise FileNotFoundError(f"Nenhum arquivo MAGEIS em {caminho_vapA_MAGEIS} para o intervalo.")

# Escolher o primeiro arquivo HOPE e MAGEIS do dia (você pode adaptar se quiser juntar múltiplos arquivos)
arquivo_cdf_HOPE = os.path.join(caminho_vapA_HOPE, arquivos_vapA_HOPE[0])
arquivo_cdf_MAGEIS = os.path.join(caminho_vapA_MAGEIS, arquivos_vapA_MAGEIS[0])

# %% ---------------------------- 4. ABRIR CDFs E INSPECIONAR ----------
cdf_hope = cdflib.CDF(arquivo_cdf_HOPE)
cdf_mageis = cdflib.CDF(arquivo_cdf_MAGEIS)

print("HOPE rVariables:", cdf_hope.cdf_info().rVariables)
print("HOPE zVariables:", cdf_hope.cdf_info().zVariables)
print("MAGEIS rVariables:", cdf_mageis.cdf_info().rVariables)
print("MAGEIS zVariables:", cdf_mageis.cdf_info().zVariables)


# %% ---------------------------- 5. EXTRAIR VARIÁVEIS HOPE ----------
tempo_hope = cdf_hope['Epoch_Ion']            # epochs
fpdu_hope  = cdf_hope['FPDU']                 # proton flux (t, pitch, energy)
fpdo_hope  = cdf_hope['FPDO']                 # omnidirectional
energies_hope = cdf_hope['HOPE_ENERGY_Ion']
pitch_hope = cdf_hope['PITCH_ANGLE']

# Converter tempo para array de datetime.datetime
#tempo_hope_dt = np.array(cdflib.cdfepoch.to_datetime(tempo_hope))
print("FPDU HOPE shape:", fpdu_hope.shape)
print("FPDO HOPE shape:", fpdo_hope.shape)
print("HOPE energies shape:", energies_hope.shape)
print("HOPE pitch shape:", pitch_hope.shape)
#print("tempo_hope_dt sample:", tempo_hope_dt[:5])

# canais HOPE selecionados
flux_hope_E66 = fpdu_hope[:, :, 66].T   # (pitch, time)
flux_hope_E65 = fpdu_hope[:, :, 65].T
flux_hope_E64 = fpdu_hope[:, :, 64].T
flux_hope_E62 = fpdu_hope[:, :, 62].T
flux_hope_E59 = fpdu_hope[:, :, 59].T
flux_hope_E57 = fpdu_hope[:, :, 57].T
flux_hope_E54 = fpdu_hope[:, :, 54].T
flux_hope_E51 = fpdu_hope[:, :, 51].T


# %% ---------------------------- 6. EXTRAIR VARIÁVEIS MAGEIS ----------

tempo_mageis = cdf_mageis['Epoch']
fpdu_mageis  = cdf_mageis['FPDU']   # shape (time, pitch, energy)
print("FPDU MAGEIS shape (t,p,e):", fpdu_mageis.shape)

# Selecionar apenas pitch angle de 90° (índice 5)
fpdu_PA90 = fpdu_mageis[:, 6, :]   # shape (time, energy)

# Selecionar canais 1 a 10
canais = list(range(0, 15))
fluxos_mageis = fpdu_PA90[:, canais]   # shape (time, 10)

print("Fluxos MAGEIS (pitch 90°) shape:", fluxos_mageis.shape)


# %% ---------------------------- 7. CONVERTER TEMPO ----------
# Conversão dos epochs para datetime.datetime (Python) ----------
# usa pandas.to_datetime que lida com ints (ns), strings ou arrays de datetimes
tempo_hope_raw = cdflib.cdfepoch.to_datetime(tempo_hope)
tempo_mageis_raw = cdflib.cdfepoch.to_datetime(tempo_mageis)

# Converter com pandas (cria DatetimeIndex) e depois para array de datetime.datetime
tempo_hope_dt = pd.to_datetime(tempo_hope_raw).to_pydatetime()
tempo_mageis_dt = pd.to_datetime(tempo_mageis_raw).to_pydatetime()

# Diagnóstico rápido (mostra o tipo do primeiro elemento e 5 amostras)
print("tempo_hope_dt tipo:", type(tempo_hope_dt), "element type:", type(tempo_hope_dt[0]))
print("amostra tempo_hope_dt:", tempo_hope_dt[:5])
print("tempo_mageis_dt tipo:", type(tempo_mageis_dt), "element type:", type(tempo_mageis_dt[0]))
print("amostra tempo_mageis_dt:", tempo_mageis_dt[:5])
print(tempo_mageis_dt[0], tempo_mageis_dt[-1])



# %% ---------------------------- 7. PLOTS MULTIPAINEL HOPE ----------
# Usar datetime.datetime para máscara (não misturar com np.datetime64)
#mask_plot_hope = (tempo_hope_dt >= start_plot_dt) & (tempo_hope_dt <= end_plot_dt)
mask_plot_hope = (tempo_hope_dt >= start_plot_dt) & (tempo_hope_dt <= end_plot_dt)

print("HOPE: pontos no intervalo:", np.sum(mask_plot_hope))

if np.sum(mask_plot_hope) == 0:
    print("AVISO: nenhum ponto HOPE no intervalo solicitado. Verifique datas.")
else:
    tempo_plot_hope_dt = tempo_hope_dt[mask_plot_hope]
    # converter para números do matplotlib para pcolormesh
    tempo_plot_hope_mpl = mdates.date2num(tempo_plot_hope_dt)

    # extrair flux para cada canal selecionado para exibir em painel (já transpostos para (pitch, time))
    flux65_plot = flux_hope_E65[:, mask_plot_hope]
    flux66_plot = flux_hope_E66[:, mask_plot_hope]
    flux62_plot = flux_hope_E62[:, mask_plot_hope]
    flux59_plot = flux_hope_E59[:, mask_plot_hope]
    flux57_plot = flux_hope_E57[:, mask_plot_hope]
    flux54_plot = flux_hope_E54[:, mask_plot_hope]
    flux51_plot = flux_hope_E51[:, mask_plot_hope]

    painel_data = [
        (flux62_plot, 62),
        (flux57_plot, 57),
        (flux51_plot, 51),
    ]

    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    panel_labels = ["(a)", "(b)", "(c)"]

    for ax, (flux_matrix, energy_channel), label in zip(axs, painel_data, panel_labels):
        # Suavização no eixo do tempo (axis=1, pois flux_matrix é (pitch, time))
        flux_smooth = gaussian_filter1d(flux_matrix, sigma=0.7, axis=1)

        # Evitar zeros antes do log
        flux_smooth = np.where(flux_smooth > 0, flux_smooth, np.nan)

        # log10
        flux_log = np.log10(flux_smooth)

        # limites robustos (se houver dados finitos)
        valid = flux_log[np.isfinite(flux_log)]
        if valid.size == 0:
            vmin, vmax = -3, 2
        else:
            vmin = np.nanpercentile(valid, 10)
            vmax = np.nanpercentile(valid, 90)

        # pcolormesh espera eixos 1D para x e y; usar mdates.num2date apenas para ticks
        # construir grade temporal para pcolormesh: usar tempo_mpl e pitch_hope
        # pcolormesh requer que x and y be monotonic increasing arrays
        # usamos tempo_plot_hope_mpl (1D) e pitch_hope (1D)
        try:
            im = ax.pcolormesh(
                tempo_plot_hope_mpl,
                pitch_hope,
                flux_log,
                shading='auto',
                vmin=vmin,
                vmax=vmax,
            )
        except Exception as e:
            print("Erro no pcolormesh:", e)
            continue

        ax.set_ylabel("Pitch Angle (deg)", fontsize=12)
        ax.set_ylim(20, 170)
        ax.tick_params(axis='both', labelsize=12)

        fig.colorbar(im, ax=ax, label="log10(FPDU)")

        # Título
        ax.text(
            0.5, 1.08,
            f"{label}  Energy: {energy_channel}",
            transform=ax.transAxes,
            ha='center', va='bottom',
            fontsize=12
        )

    # formatar eixo x com horas
    axs[-1].set_xlabel("Time (UT)", fontsize=12)
    # converter ticks de volta para datetime para legibilidade
    axs[-1].xaxis_date()
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()

    plt.tight_layout()
    fig_path = os.path.join(outdir_figs, "ICME_VAPB_HOPE.png")
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    print("Salvou HOPE colormap em:", fig_path)
    plt.show()


# %% ---------------------- 8. PLOT HOPE: FPDO EM SÉRIES TEMPORAIS ----------------------
# Reaplicar máscara (tempo HOPE)
mask_plot_hope = (tempo_hope_dt >= start_plot_dt) & (tempo_hope_dt <= end_plot_dt)
tempo_plot_hope_dt = tempo_hope_dt[mask_plot_hope]
tempo_plot_hope_mpl = mdates.date2num(tempo_plot_hope_dt)

fig, ax = plt.subplots(figsize=(14, 6))

channels = [51, 54, 57, 59, 62, 64, 65, 66]
energy_labels = {
    51: "~4.7 keV",
    54: "~6.6 keV",
    57: "~9.3 keV",
    59: "~12 keV",
    62: "~16.4 keV",
    64: "~20 keV",
    65: "~23.2 keV",
    66: "~26.0 keV",
}

if tempo_plot_hope_dt.size == 0:
    print("AVISO: nenhum ponto HOPE para séries temporais no intervalo solicitado.")
else:
    for ch in channels:
        flux = fpdo_hope[mask_plot_hope, ch]

        # substituir zeros por nan
        flux = np.where(flux <= 0, np.nan, flux)

        # suavização opcional
        flux_smooth = gaussian_filter1d(flux, sigma=0.5)

        ax.plot(
            tempo_plot_hope_dt,
            flux_smooth,
            label=energy_labels.get(ch, f"ch{ch}"),
            linewidth=1.3
        )

    ax.set_yscale("log")
    ax.set_ylabel("Omnidirectional Flux (cm⁻² s⁻¹ sr⁻¹ keV⁻¹)")
    ax.set_xlabel("Time (UT)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.set_title("HOPE Ion Omnidirectional Flux — Time Series (5–30 keV)")

    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()

# %% ---------------------- 9. PLOT HOPE: FPDO EM SÉRIES TEMPORAIS COM SMOOTH ----------------------
mask_plot_hope = (tempo_hope_dt >= start_plot_dt) & (tempo_hope_dt <= end_plot_dt)
tempo_plot_hope_dt = tempo_hope_dt[mask_plot_hope]

fig, ax = plt.subplots(figsize=(14, 7))

channels = [50, 51, 52, 53, 54, 55, 56, 62, 64]
energy_labels = {
    50: "~4.1 keV",
    51: "~4.7 keV",
    52: "~5.2 keV",
    53: "~5.9 keV",
    54: "~6.6 keV",
    55: "~7.4 keV",
    56: "~8.3 keV",
    62: "~16.4 keV",
    64: "~20.7 keV",
}

if tempo_plot_hope_dt.size == 0:
    print("AVISO: nenhum ponto HOPE para séries temporais normalizadas no intervalo solicitado.")
else:
    for ch in channels:
        flux = fpdo_hope[mask_plot_hope, ch]

        # 1) substituir zeros por nan
        flux = np.where(flux <= 0, np.nan, flux)

        # 2) suavização mais forte
        flux_smooth = gaussian_filter1d(flux, sigma=5)

        # 3) normalização pelo nível médio pré-evento
        baseline = np.nanmedian(flux_smooth)
        if np.isfinite(baseline) and baseline != 0:
            flux_norm = flux_smooth / baseline
            flux_log = np.log10(flux_norm)
        else:
            flux_log = np.log10(np.where(flux_smooth > 0, flux_smooth, np.nan))

        ax.plot(
            tempo_plot_hope_dt,
            flux_log,
            label=energy_labels.get(ch, f"ch{ch}"),
            linewidth=1.4
        )

    ax.set_ylabel("log10(Flux / Median)")
    ax.set_xlabel("Time (UT)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.set_title("HOPE Ion Omnidirectional Flux — Realce de Injeções (Normalizado)")

    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2)

    plt.tight_layout()
    plt.show()


# %% ---------------------------- 10. PLOT MAGEIS — SÉRIES TEMPORAIS ----------------------------
# Aplicar máscara MAGEIS (mesmo intervalo)
mask_plot_mageis = (tempo_mageis_dt >= start_plot_dt) & (tempo_mageis_dt <= end_plot_dt)
print("MAGEIS: pontos no intervalo:", np.sum(mask_plot_mageis))

# diagnóstico rápido para MAGEIS no intervalo escolhido
mask_plot_mageis = (tempo_mageis_dt >= start_plot_dt) & (tempo_mageis_dt <= end_plot_dt)
print("MAGEIS: pontos no intervalo:", np.sum(mask_plot_mageis))


if np.sum(mask_plot_mageis) == 0:
    print("AVISO: nenhum ponto MAGEIS no intervalo solicitado. Verifique datas.")
else:
    tempo_plot_mageis_dt = tempo_mageis_dt[mask_plot_mageis]

    # fluxos_mageis já tem shape (time, 10)
    fluxos_plot = fluxos_mageis[mask_plot_mageis, :]   # (time_in_interval, 10)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, canal in enumerate(canais):
        series = fluxos_plot[:, i]
        # substituir zeros por nan
        series = np.where(series <= 0, np.nan, series)
        # suavizar levemente
        series_smooth = gaussian_filter1d(series, sigma=1)
        ax.plot(tempo_plot_mageis_dt, series_smooth, label=f'Canal {i+1}')

    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Tempo (UT)")
    ax.set_ylabel("Fluxo de Prótons (FPDU)")
    ax.set_title("VAP-B MagEIS — Séries Temporais do Fluxo de Prótons (Canais 1–10)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.legend(loc='upper right', fontsize=8)

    fig_path = os.path.join(outdir_figs, "VAPB_MAGEIS_injecao_canais1a10.png")
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    print("Salvou MAGEIS timeseries em:", fig_path)
    plt.tight_layout()
    plt.show()





# %% ---------------------------- 10. PLOT MAGEIS — SÉRIES TEMPORAIS (COM SMOOTH) ----------------------------
# Aplicar máscara MAGEIS (mesmo intervalo)
mask_plot_mageis = (tempo_mageis_dt >= start_plot_dt) & (tempo_mageis_dt <= end_plot_dt)
print("MAGEIS: pontos no intervalo:", np.sum(mask_plot_mageis))

if np.sum(mask_plot_mageis) == 0:
    print("AVISO: nenhum ponto MAGEIS no intervalo solicitado. Verifique datas.")
else:
    tempo_plot_mageis_dt = tempo_mageis_dt[mask_plot_mageis]

    # fluxos_mageis já tem shape (time, 10)
    fluxos_plot = fluxos_mageis[mask_plot_mageis, :]   # (time_in_interval, 10)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, canal in enumerate(canais):
        series = fluxos_plot[:, i]

        # 1) substituir zeros por nan
        series = np.where(series <= 0, np.nan, series)

        # 2) suavização mais forte (para reduzir gaps/oscilações)
        series_smooth = gaussian_filter1d(series, sigma=5)

        # 3) normalização pelo nível médio pré-evento (opcional, se quiser igual HOPE)
        baseline = np.nanmedian(series_smooth)
        if np.isfinite(baseline) and baseline != 0:
            series_norm = series_smooth / baseline
            series_plot = np.log10(series_norm)
        else:
            series_plot = np.log10(np.where(series_smooth > 0, series_smooth, np.nan))

        ax.plot(
            tempo_plot_mageis_dt,
            series_plot,
            label=f'Canal {i+1}',
            linewidth=1.4
        )

    ax.set_yscale('linear')  # já que aplicamos log acima
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Tempo (UT)")
    ax.set_ylabel("Fluxo de Prótons (log10, normalizado)")
    ax.set_title("VAP-B MagEIS — Séries Temporais do Fluxo de Prótons (Pitch 90°)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.legend(loc='upper right', fontsize=8)

    fig_path = os.path.join(outdir_figs, "VAPB_MAGEIS_injecao_canais1a10_log.png")
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    print("Salvou MAGEIS timeseries suavizadas em:", fig_path)
    plt.tight_layout()
    plt.show()

# %%


#%%PLOTS HOPE E MAGEIS SUBPLOTS
# %% ---------------------- 10. PLOTS HOPE E MAGEIS — SUBPLOTS ----------------------

# Máscaras de tempo
mask_plot_hope   = (tempo_hope_dt   >= start_plot_dt) & (tempo_hope_dt   <= end_plot_dt)
mask_plot_mageis = (tempo_mageis_dt >= start_plot_dt) & (tempo_mageis_dt <= end_plot_dt)

tempo_plot_hope_dt   = tempo_hope_dt[mask_plot_hope]
tempo_plot_mageis_dt = tempo_mageis_dt[mask_plot_mageis]

fig, axs = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
ax1, ax2 = axs

# ========================== 1) HOPE — FPDO (Omnidirectional) ==========================

channels_hope = [51, 54, 57, 59, 62, 64, 65, 66]
energy_labels_hope = {
    51: "~4.7 keV",
    54: "~6.6 keV",
    57: "~9.3 keV",
    59: "~12 keV",
    62: "~16.4 keV",
    64: "~20 keV",
    65: "~23.2 keV",
    66: "~26.0 keV",
}


# ========================== 1) HOPE — FPDO (Omnidirectional) ==========================

channels_hope = [51, 54, 57, 59, 62, 64, 65, 66]
energy_labels_hope = {
    51: "~4.7 keV",
    54: "~6.6 keV",
    57: "~9.3 keV",
    59: "~12 keV",
    62: "~16.4 keV",
    64: "~20 keV",
    65: "~23.2 keV",
    66: "~26.0 keV",
}

if tempo_plot_hope_dt.size == 0:
    ax1.text(0.5, 0.5, "No HOPE data in interval", ha='center')
else:
    for ch in channels_hope:

        # extrai
        flux = fpdo_hope[mask_plot_hope, ch]

        # remove zeros e negativos
        flux = np.where(flux <= 0, np.nan, flux)

        # aplica suavização (ajuste o sigma conforme desejar)
        flux_smooth = gaussian_filter1d(flux, sigma=0.6)

        # plota o dado suavizado
        ax1.plot(tempo_plot_hope_dt, flux_smooth,
                 label=energy_labels_hope[ch], linewidth=1.2)

#if tempo_plot_hope_dt.size == 0:
#    ax1.text(0.5, 0.5, "No HOPE data in interval", ha='center')
#else:
#    for ch in channels_hope:
#        flux = fpdo_hope[mask_plot_hope, ch]
#
#        flux = np.where(flux <= 0, np.nan, flux)
#        flux_smooth = gaussian_filter1d(flux, sigma=0.6)
#
#        ax1.plot(tempo_plot_hope_dt, flux_smooth, label=energy_labels_hope[ch], linewidth=1.2)



ax1.set_yscale("log")
ax1.set_ylim(1e4, 2e6)   # <<< ajuste aqui os limites desejados
ax1.set_ylabel("HOPE Omnidirectional Flux\n(cm⁻² s⁻¹ sr⁻¹ keV⁻¹)", fontsize=12)
ax1.set_title("HOPE (5–30 keV) — Time Series", fontsize=13)
ax1.grid(True, which="both", linestyle="--", alpha=0.4)
ax1.legend(loc="upper left", ncol=2, fontsize=9)


# ========================== 2) MAGEIS — FPDU (pitch = 90°, energy channels) ==========================

if tempo_plot_mageis_dt.size == 0:
    ax2.text(0.5, 0.5, "No MAGEIS data in interval", ha='center')
else:
    canais = list(range(0, 10))
    for i, ch in enumerate(canais):
        flux = fluxos_mageis[:, i]
        flux = np.where(flux <= 0, np.nan, flux)
        flux_smooth = gaussian_filter1d(flux, sigma=0.8)

        ax2.plot(tempo_plot_mageis_dt, flux_smooth, linewidth=1.1, label=f"ch{ch}")

ax2.set_yscale("log")
ax2.set_ylabel("MAGEIS Proton Flux\n(pitch 90°)", fontsize=12)
ax2.set_xlabel("Time (UT)", fontsize=12)
ax2.set_title("MAGEIS Proton Flux — Time Series (PA=90°)", fontsize=13)
ax2.grid(True, which="both", linestyle="--", alpha=0.4)
ax2.legend(loc="upper left", ncol=3, fontsize=8)

# Formatação do eixo de tempo
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
fig.autofmt_xdate()

plt.tight_layout()

# Salvar
fig_path = os.path.join(outdir_figs, "VAPA_HOPE_MAGEIS_SUBPLOTS.png")
fig.savefig(fig_path, dpi=300, bbox_inches='tight')
print("Figura salva em:", fig_path)

plt.show()

# %%
