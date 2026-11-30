"""
*PLOTS DE INJEÇÃO USANDO A SONDA VAP-B*

Ddos em CDF baixados de:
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
import numpy as np
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import missingno as msno
import pandas as pd
from scipy.ndimage import gaussian_filter1d


# %% ---------------------------- 1. INTERVALO DE TEMPO --------------
start_time = dt.datetime(2014, 12, 22, 0, 0)
end_time   = dt.datetime(2014, 12, 23, 0, 0)


# %% ---------------------------- 2. CAMINHO -------------------------
caminho_vapB_HOPE = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_B\VAP_B_HOPE'
caminho_vapB_MAGEIS = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_B\VAP_B_MAGEIS'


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

arquivos_vapB_HOPE = listar_arquivos(caminho_vapB_HOPE, start_time, end_time)
arquivos_vapB_MAGEIS = listar_arquivos(caminho_vapB_MAGEIS, start_time, end_time)

print(f"VAP-B HOPE: {len(arquivos_vapB_HOPE)} arquivos")
print(f"VAP-B MAGEIS: {len(arquivos_vapB_MAGEIS)} arquivos")

# Identificar as variáveis existentes nos dados do VAP-B HOPE
# Escolher o primeiro arquivo HOPE
arquivo_cdf_HOPE = os.path.join(caminho_vapB_HOPE, arquivos_vapB_HOPE[0])

# Abrir com cdflib
cdf_hope = cdflib.CDF(arquivo_cdf_HOPE)

# Exibir variáveis rVariables e zVariables
print("rVariables:")
print(cdf_hope.cdf_info().rVariables)
print("\nzVariables:")
print(cdf_hope.cdf_info().zVariables)




# %% ---------------------------- 4. EXTRAIR VARIÁVEIS HOPE ----------

tempo_hope = cdf_hope['Epoch_Ion']
fpdu_hope  = cdf_hope['FPDU']     # proton flux, unidirectional por energia e PA
fpdo_hope  = cdf_hope['FPDO']     # proton flux, omnidirectional
energies_hope = cdf_hope['HOPE_ENERGY_Ion']
pitch_hope = cdf_hope['PITCH_ANGLE']

print("FPDU shape:", cdf_hope['FPDU'].shape)
print("FPDO shape:", cdf_hope['FPDO'].shape)
print("Energy shape:", cdf_hope['HOPE_ENERGY_Ion'].shape)
print("Pitch angles shape:", cdf_hope['PITCH_ANGLE'].shape)

#converte tempo para datetime
#tempo_hope_dt = cdflib.cdfepoch.to_datetime(tempo_hope)
# Converte e força array numpy de datetime
tempo_hope_dt = np.array(cdflib.cdfepoch.to_datetime(tempo_hope))

print(type(tempo_hope_dt))
print(type(tempo_hope_dt[0]))
print(tempo_hope_dt[:5])


# %% ---------------------------- 5. CANAIS DE ENERGIA HOPE PARA PLOT FLUXO X PA ----------
#Seleciona canal de energia
flux_hope_E66 = fpdu_hope[:, :, 66].T   # vira (pitch, tempo)
flux_hope_E65 = fpdu_hope[:, :, 65].T   # vira (pitch, tempo)
flux_hope_E64 = fpdu_hope[:, :, 64].T   # vira (pitch, tempo)
flux_hope_E62 = fpdu_hope[:, :, 62].T   # vira (pitch, tempo)
flux_hope_E59 = fpdu_hope[:, :, 59].T   # vira (pitch, tempo)
flux_hope_E57 = fpdu_hope[:, :, 57].T   # vira (pitch, tempo)
flux_hope_E54 = fpdu_hope[:, :, 54].T   # vira (pitch, tempo)
flux_hope_E51 = fpdu_hope[:, :, 51].T   # vira (pitch, tempo)



#%% ---------------------------- 6. EXTRAIR VARIÁVEIS MAGEIS ----------
# Identificar as variáveis existentes nos dados do VAP-B MAGEIS
# Escolher o primeiro arquivo MAGEIS
arquivo_cdf_MAGEIS = os.path.join(caminho_vapB_MAGEIS, arquivos_vapB_MAGEIS[0])

# Abrir com cdflib
cdf_mageis = cdflib.CDF(arquivo_cdf_MAGEIS)

# Exibir variáveis rVariables e zVariables
print("rVariables:")
print(cdf_mageis.cdf_info().rVariables)
print("\nzVariables:")
print(cdf_mageis.cdf_info().zVariables)

# Extrair variáveis MAGEIS
tempo_mageis = cdf_mageis['Epoch']  
fpdu_mageis  = cdf_mageis['FPDU']   # shape: (time, pitch, energy)

# Converter tempo para datetime
tempo_mageis_dt = np.array(cdflib.cdfepoch.to_datetime(tempo_mageis))

print("FPDU shape (t, pitch, energy):", fpdu_mageis.shape)

# SÉRIE TEMPORAL PARA CANAIS 1 A 10
# Média sobre os pitch angles para reduzir ruído
fpdu_meanPA = np.nanmean(fpdu_mageis, axis=1)    # vira shape (time, energy)

# Selecionar canais 1 a 10
canais = list(range(0, 10))   # índices 0–9 correspondem aos canais 1–10
fluxos = fpdu_meanPA[:, canais]

# %% ---------------------------- 7. PLOTS MULTIPAINEL HOPE  ----------

energy_labels = {
    51: "~4.7 keV",
    54: "~6.6 keV",
    57: "~9.3 keV",
    62: "~16.4 keV",
    65: "~23.2 keV",
    66: "~26.0 keV"
}
start_plot = np.datetime64(dt.datetime(2014, 12, 22, 18, 0))
end_plot   = np.datetime64(dt.datetime(2014, 12, 22, 19, 0))

mask_plot = (tempo_hope_dt >= start_plot) & (tempo_hope_dt <= end_plot)

# Dados filtrados
tempo_plot = tempo_hope_dt[mask_plot]

#flux65_plot = flux_hope_E65[:, mask_plot]
flux65_plot = flux_hope_E65[:, mask_plot]
flux66_plot = flux_hope_E66[:, mask_plot]
flux62_plot = flux_hope_E62[:, mask_plot]
flux59_plot = flux_hope_E59[:, mask_plot]
flux57_plot = flux_hope_E57[:, mask_plot]
flux54_plot = flux_hope_E54[:, mask_plot]
flux51_plot = flux_hope_E51[:, mask_plot]

# Lista organizada dos painéis
painel_data = [
    (flux62_plot, 62),
    (flux57_plot, 57),
    (flux51_plot, 51),
]

fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

panel_labels = ["(a)", "(b)", "(c)"]

for ax, (flux_matrix, energy_channel), label in zip(axs, painel_data, panel_labels):

    # 1. Suavização temporal
    flux_smooth = gaussian_filter1d(flux_matrix, sigma=0.7, axis=1)

    # 2. Evita log de zero
    flux_smooth = np.where(flux_smooth > 0, flux_smooth, np.nan)

    # 3. Log10
    flux_log = np.log10(flux_smooth)

    # 4. Escala robusta real para este painel
    valid = flux_log[np.isfinite(flux_log)]
    vmin = np.nanpercentile(valid, 10)
    vmax = np.nanpercentile(valid, 90)

    # 5. pcolormesh
    im = ax.pcolormesh(
        tempo_plot,
        pitch_hope,
        flux_log,
        shading='auto',
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_ylabel("Pitch Angle (deg)", fontsize=12)
    ax.set_ylim(20, 170)
    ax.tick_params(axis='both', labelsize=12)

    fig.colorbar(im, ax=ax, label="log10(FPDU)")

    # Título
    ax.text(
        0.5, 1.08,
        f"{label}  Energy: {energy_labels[energy_channel]}",
        transform=ax.transAxes,
        ha='center', va='bottom',
        fontsize=12
    )



axs[-1].set_xlabel("Time (UT)", fontsize=12)
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))

plt.tight_layout()
fig.savefig(r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\ICME_VAPB_HOPE.png", dpi=300, bbox_inches='tight')
plt.show()



# %% ---------------------- 8. PLOT HOPE: FPDO EM SÉRIES TEMPORAIS ----------------------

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

# Filtrar tempo
mask_plot = (tempo_hope_dt >= start_plot) & (tempo_hope_dt <= end_plot)
tempo_plot = tempo_hope_dt[mask_plot]

fig, ax = plt.subplots(figsize=(14, 6))

for ch in channels:
    flux = fpdo_hope[mask_plot, ch]

    # suavização opcional
    flux_smooth = gaussian_filter1d(flux, sigma=0.5)

    ax.plot(
        tempo_plot,
        flux_smooth,
        label=energy_labels[ch],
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

channels = [50, 51, 52, 53, 54, 55, 56, 62, 64]

energy_labels = {
    50: "~4.1 keV",
    51: "~4.7 keV",
    52: "~5.2 keV",
    53: "~5.9 keV",
    54: "~6.6 keV",
    55: "~7.4 keV",
    56: "~8.3 keV",
    #57: "~9.3 keV",
    #58: "~10.4 keV",
    #59: "~11.7 keV",
    #60: "~13.1 keV",
    62: "~16.4 keV",
    64: "~20.7 keV",
    #65: "~23.2 keV",
    #66: "~26.0 keV",
}

mask_plot = (tempo_hope_dt >= start_plot) & (tempo_hope_dt <= end_plot)
tempo_plot = tempo_hope_dt[mask_plot]

fig, ax = plt.subplots(figsize=(14, 7))

for ch in channels:
    flux = fpdo_hope[mask_plot, ch]

    # 1) substituir zeros por nan
    flux = np.where(flux <= 0, np.nan, flux)

    # 2) suavização mais forte
    flux_smooth = gaussian_filter1d(flux, sigma=5)

    # 3) normalização pelo nível médio pré-evento
    baseline = np.nanmedian(flux_smooth)
    flux_norm = flux_smooth / baseline

    # 4) log para melhorar contraste
    flux_log = np.log10(flux_norm)

    ax.plot(
        tempo_plot,
        flux_log,
        label=energy_labels[ch],
        linewidth=1.4
    )

# ajustes do plot
ax.set_ylabel("log10(Flux / Median)")
ax.set_xlabel("Time (UT)")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
ax.set_title("HOPE Ion Omnidirectional Flux — Realce de Injeções (Normalizado)")

ax.grid(True, which="both", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", ncol=2)

plt.tight_layout()
plt.show()




# %% ---------------------------- 10. PLOT MAGEIS — SÉRIES TEMPORAIS ----------------------------


# ------------------------ PLOT ------------------------
plt.figure(figsize=(12, 6))

for i, canal in enumerate(canais):
    plt.plot(tempo_mageis_dt, fluxos[:, i], label=f'Canal {i+1}')

plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.xlabel("Tempo")
plt.ylabel("Fluxo de Prótons (FPDU)")
plt.title("VAP-B MagEIS — Séries Temporais do Fluxo de Prótons (Canais 1–10)")
plt.legend(loc='upper right', fontsize=8)

# salvar figura
plt.savefig(r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\VAPB_MAGEIS_injecao_canais1a10.png",
            dpi=300,
            bbox_inches='tight')

plt.show()




# %% ---------------------------- 7. VERSÃO ANTIGA DO FLUXO POR PITCH ANGLES  ----------

energy_labels = {
    51: "~4.7 keV",
    54: "~6.6 keV",
    57: "~9.3 keV",
    62: "~16.4 keV",
    65: "~23.2 keV",
    66: "~26.0 keV"
}
start_plot = np.datetime64(dt.datetime(2014, 12, 22, 17, 0))
end_plot   = np.datetime64(dt.datetime(2014, 12, 22, 19, 0))

mask_plot = (tempo_hope_dt >= start_plot) & (tempo_hope_dt <= end_plot)

# Dados filtrados
tempo_plot = tempo_hope_dt[mask_plot]

#flux65_plot = flux_hope_E65[:, mask_plot]
flux65_plot = flux_hope_E65[:, mask_plot]
flux66_plot = flux_hope_E66[:, mask_plot]
flux62_plot = flux_hope_E62[:, mask_plot]
flux59_plot = flux_hope_E59[:, mask_plot]
flux57_plot = flux_hope_E57[:, mask_plot]
flux54_plot = flux_hope_E54[:, mask_plot]
flux51_plot = flux_hope_E51[:, mask_plot]

# Lista organizada dos painéis
painel_data = [
    (flux62_plot, 62),
    (flux57_plot, 57),
    (flux51_plot, 51),
]

fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

panel_labels = ["(a)", "(b)", "(c)"]

for ax, (flux_matrix, energy_channel), label in zip(axs, painel_data, panel_labels):

    # 1. Suavização temporal
    flux_smooth = gaussian_filter1d(flux_matrix, sigma=1, axis=1)

    # 2. Log10 + contraste robusto
    flux_log = np.log10(flux_smooth)
    vmin = np.nanpercentile(flux_log, 10)
    vmax = np.nanpercentile(flux_log, 99)

    # 3. pcolormesh suave
    im = ax.pcolormesh(
        tempo_plot,
        pitch_hope,
        flux_log,
        shading='auto',
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_ylabel("Pitch Angle (deg)", fontsize=12)
    ax.set_ylim(20, 170)
    ax.tick_params(axis='both', labelsize=12)

    fig.colorbar(im, ax=ax, label="log10(FPDU)")

    # Título correto por painel
    ax.text(
        0.5, 1.08,
        f"{label}  Energy: {energy_labels[energy_channel]}",
        transform=ax.transAxes,
        ha='center', va='bottom',
        fontsize=12
    )


axs[-1].set_xlabel("Time (UT)", fontsize=12)
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))

plt.tight_layout()
fig.savefig(r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\ICME_VAPB_HOPE.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
