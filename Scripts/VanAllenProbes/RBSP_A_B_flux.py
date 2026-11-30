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
start_time = dt.datetime(2013, 9, 30, 0, 0)
end_time   = dt.datetime(2013, 10, 3, 0, 0)



# %% ---------------------------- 2. CAMINHOS -------------------------
caminho_vapA = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_A\VAP_A_REPT'
caminho_vapB = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_B\VAP_B_REPT'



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

arquivos_vapA = listar_arquivos(caminho_vapA, start_time, end_time)
arquivos_vapB = listar_arquivos(caminho_vapB, start_time, end_time)

print(f"VAP-A: {len(arquivos_vapA)} arquivos")
print(f"VAP-B: {len(arquivos_vapB)} arquivos")



# %% ---------------------------- 4. FUNÇÃO PARA ABRIR E CONCATENAR DADOS ----------
def abrir_concatenar(caminho, arquivos):
    epochs_all = []
    Lstar_all  = []
    flux_all   = []
    energy_all = []
    alpha_all  = []

    for nome_arq in arquivos:
        cdf = cdflib.CDF(os.path.join(caminho, nome_arq))

        epochs_all.append(cdf['Epoch'][:])
        Lstar_all.append(cdf['L_star'][:])
        flux_all.append(cdf['FEDU'][:])
        energy_all.append(cdf['FEDU_Energy'][:])
        alpha_all.append(cdf['FEDU_Alpha'][:])

    # Concatenar
    epochs_all  = np.concatenate(epochs_all)
    Lstar_all   = np.concatenate(Lstar_all)
    flux_all    = np.concatenate(flux_all)
    energy_all  = np.concatenate(energy_all)
    alpha_all   = np.concatenate(alpha_all)

    epochs_dt = cdflib.cdfepoch.to_datetime(epochs_all)

    return epochs_dt, Lstar_all, flux_all, energy_all, alpha_all

# ---------------------------- ABRIR DADOS VAP-A -------------------------
epochs_dt_vapA, Lstar_all_vapA, flux_all_vapA, energy_all_vapA, alpha_all_vapA = abrir_concatenar(caminho_vapA, arquivos_vapA)
print(f"VAP-A carregado: {epochs_dt_vapA[0]} → {epochs_dt_vapA[-1]}")

# ---------------------------- ABRIR DADOS VAP-B -------------------------
epochs_dt_vapB, Lstar_all_vapB, flux_all_vapB, energy_all_vapB, alpha_all_vapB = abrir_concatenar(caminho_vapB, arquivos_vapB)
print(f"VAP-B carregado: {epochs_dt_vapB[0]} → {epochs_dt_vapB[-1]}")



# %% ---------------------------- 5. LIMPAR DADOS ---------------------

def limpar_dados(flux, Lstar, limiar_espurio=-1e25, L_min=0.1, L_max=8.0):
    """
    Limpa os dados de fluxos e L*:
    - Converte flux para float
    - Substitui valores espúrios por NaN
    - Substitui L* fora do intervalo físico por NaN
    """
    flux_limpo = flux.astype(float)
    flux_limpo[flux_limpo < limiar_espurio] = np.nan

    Lstar_limpo = Lstar.copy()
    Lstar_limpo[(Lstar_limpo < L_min) | (Lstar_limpo > L_max)] = np.nan

    return flux_limpo, Lstar_limpo

# Limpar dados da VAP-A
flux_all_vapA, Lstar_all_vapA = limpar_dados(flux_all_vapA, Lstar_all_vapA)

# Limpar dados da VAP-B
flux_all_vapB, Lstar_all_vapB = limpar_dados(flux_all_vapB, Lstar_all_vapB)

# Conferir shapes e exemplos
print("VAP-A: flux limpo =", flux_all_vapA.shape, ", L* limpo =", Lstar_all_vapA.shape)
print("VAP-B: flux limpo =", flux_all_vapB.shape, ", L* limpo =", Lstar_all_vapB.shape)



# %% ---------------------------- 6. CÁLCULO DO FLUXO OMNIDIRECTIONAL ------

# ---------------- VAP-A ----------------

# Mostrar todos os canais de energia disponíveis
print("Canais de energia disponíveis (MeV):")
for i, e in enumerate(energy_all_vapA):
    print(f"Índice {i}: {e:.2f} MeV")

# Energias desejadas
target_energies_vapA = [1.80, 2.10, 2.60, 3.40]

# Encontrar índices dos canais mais próximos
indices = [np.argmin(np.abs(energy_all_vapA - E)) for E in target_energies_vapA]

# Mostrar seleção
print("Canais selecionados:")
for E, idx in zip(target_energies_vapA, indices):
    print(f"{E:.2f} MeV → {energy_all_vapA[idx]:.2f} MeV (índice {idx})")

# Criar variáveis separadas para cada canal de energia
flux_omni_1p8_vapA = np.nanmean(flux_all_vapA[:, :, indices[0]], axis=1)  # 1.80 MeV
flux_omni_2p1_vapA = np.nanmean(flux_all_vapA[:, :, indices[1]], axis=1)  # 2.10 MeV
flux_omni_2p6_vapA = np.nanmean(flux_all_vapA[:, :, indices[2]], axis=1)  # 2.60 MeV
flux_omni_3p4_vapA = np.nanmean(flux_all_vapA[:, :, indices[3]], axis=1)  # 3.40 MeV


# ---------------- VAP-B ----------------
# Mostrar todos os canais de energia disponíveis
print("Canais de energia disponíveis (MeV):")
for i, e in enumerate(energy_all_vapB):
    print(f"Índice {i}: {e:.2f} MeV")

# Energias desejadas
target_energies_vapB = [1.80, 2.10, 2.60, 3.40]

# Encontrar índices dos canais mais próximos
indices = [np.argmin(np.abs(energy_all_vapB - E)) for E in target_energies_vapB]

# Mostrar seleção
print("Canais selecionados:")
for E, idx in zip(target_energies_vapB, indices):
    print(f"{E:.2f} MeV → {energy_all_vapB[idx]:.2f} MeV (índice {idx})")

# Criar variáveis separadas para cada canal de energia
flux_omni_1p8_vapB = np.nanmean(flux_all_vapB[:, :, indices[0]], axis=1)  # 1.80 MeV
flux_omni_2p1_vapB = np.nanmean(flux_all_vapB[:, :, indices[1]], axis=1)  # 2.10 MeV
flux_omni_2p6_vapB = np.nanmean(flux_all_vapB[:, :, indices[2]], axis=1)  # 2.60 MeV
flux_omni_3p4_vapB = np.nanmean(flux_all_vapB[:, :, indices[3]], axis=1)  # 3.40 MeV



# %% ---------------------------- 7a. GRID (VAP-A: time × L*) ------------------------

# Converter epochs para float em dias desde 1970
time_float_vapA = (epochs_dt_vapA - np.datetime64('1970-01-01T00:00:00Z')) / np.timedelta64(1, 'D')

# Filtrar apenas pontos válidos
valid_vapA = np.isfinite(flux_omni_2p1_vapA) & np.isfinite(Lstar_all_vapA)
time_valid_vapA = time_float_vapA[valid_vapA]
L_valid_vapA = Lstar_all_vapA[valid_vapA]
flux_valid_vapA = flux_omni_2p1_vapA[valid_vapA]

# Grid de L* fixo
L_min, L_max, dL = 1.7, 6, 0.01
L_grid_vapA = np.arange(L_min, L_max + dL, dL)

# Grid de tempo fixo (0.01 h)
dt_hours = 0.01
dt_days = dt_hours / 24
time_grid_vapA = np.arange(time_valid_vapA.min(), time_valid_vapA.max(), dt_days)

# Escalar variáveis para 0..1
time_scaled_vapA = (time_valid_vapA - time_valid_vapA.min()) / (time_valid_vapA.max() - time_valid_vapA.min())
L_scaled_vapA = (L_valid_vapA - L_valid_vapA.min()) / (L_valid_vapA.max() - L_valid_vapA.min())
time_grid_scaled_vapA = (time_grid_vapA - time_valid_vapA.min()) / (time_valid_vapA.max() - time_valid_vapA.min())
L_grid_scaled_vapA = (L_grid_vapA - L_valid_vapA.min()) / (L_valid_vapA.max() - L_valid_vapA.min())

# Criar meshgrid alvo
T_grid_mesh_vapA, L_grid_mesh_vapA = np.meshgrid(time_grid_scaled_vapA, L_grid_scaled_vapA)

# Interpolação linear
flux_interp_vapA = griddata(
    points=np.column_stack([time_scaled_vapA, L_scaled_vapA]),
    values=flux_valid_vapA,
    xi=(T_grid_mesh_vapA, L_grid_mesh_vapA),
    method='linear',
    fill_value=np.nan
)

print("VAP-A: Interpolação concluída!")
print("Formato do grid:", flux_interp_vapA.shape)



# %% ---------------------------- 7b. GRID (VAP-B: time × L*) ------------------------

# Converter epochs para float em dias desde 1970
time_float_vapB = (epochs_dt_vapB - np.datetime64('1970-01-01T00:00:00Z')) / np.timedelta64(1, 'D')

# Filtrar apenas pontos válidos
valid_vapB = np.isfinite(flux_omni_2p1_vapB) & np.isfinite(Lstar_all_vapB)
time_valid_vapB = time_float_vapB[valid_vapB]
L_valid_vapB = Lstar_all_vapB[valid_vapB]
flux_valid_vapB = flux_omni_2p1_vapB[valid_vapB]

# Grid de L* fixo
L_grid_vapB = np.arange(L_min, L_max + dL, dL)

# Grid de tempo fixo (0.01 h)
time_grid_vapB = np.arange(time_valid_vapB.min(), time_valid_vapB.max(), dt_days)

# Escalar variáveis para 0..1
time_scaled_vapB = (time_valid_vapB - time_valid_vapB.min()) / (time_valid_vapB.max() - time_valid_vapB.min())
L_scaled_vapB = (L_valid_vapB - L_valid_vapB.min()) / (L_valid_vapB.max() - L_valid_vapB.min())
time_grid_scaled_vapB = (time_grid_vapB - time_valid_vapB.min()) / (time_valid_vapB.max() - time_valid_vapB.min())
L_grid_scaled_vapB = (L_grid_vapB - L_valid_vapB.min()) / (L_valid_vapB.max() - L_valid_vapB.min())

# Criar meshgrid alvo
T_grid_mesh_vapB, L_grid_mesh_vapB = np.meshgrid(time_grid_scaled_vapB, L_grid_scaled_vapB)

# Interpolação linear
flux_interp_vapB = griddata(
    points=np.column_stack([time_scaled_vapB, L_scaled_vapB]),
    values=flux_valid_vapB,
    xi=(T_grid_mesh_vapB, L_grid_mesh_vapB),
    method='linear',
    fill_value=np.nan
)

print("VAP-B: Interpolação concluída!")
print("Formato do grid:", flux_interp_vapB.shape)



# %% ---------------------------- 8a. PLOT FLUXO OMNIDIRECIONAL - VAP-A ---------
fig, ax = plt.subplots(figsize=(12, 4))

# Converter grid de tempo para datetime
T_grid_dt_vapA = np.array([dt.datetime.utcfromtimestamp(t*86400) for t in time_grid_vapA])

# Eixo y: L* real
L_grid_plot_vapA = L_grid_vapA

# Evitar log10 de zero ou negativo
flux_plot_vapA = np.where(flux_interp_vapA > 0, flux_interp_vapA, np.nan)

# Plot usando pcolormesh
pcm = ax.pcolormesh(
    T_grid_dt_vapA,
    L_grid_plot_vapA,
    np.log10(flux_plot_vapA),
    shading='gouraud',
    cmap='viridis'
)

ax.set_ylabel('L* [R_E]')
ienergy = indices[1]  # índice do canal 2.1 MeV
ax.set_title(f'REPT FEDU VAP A Omnidirectional Flux (Energy ≈ {energy_all_vapA[ienergy]:.2f} MeV)')

# Limites do eixo Y
ax.set_ylim(2.5, 5.5)
# Limites do eixo X
x_start = np.datetime64(dt.datetime(2013, 10, 1, 12, 0))
x_end   = np.datetime64(dt.datetime(2013, 10, 3, 12, 0))
ax.set_xlim(x_start, x_end)

# Formatação do eixo X
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Colorbar
cbar = fig.colorbar(pcm, ax=ax)
cbar.set_label(r'$\log_{10} \mathrm{(Flux\ [cm^{-2}\,s^{-1}\,sr^{-1}\,MeV^{-1}] )}$', fontsize=12)

plt.show()



# %% ---------------------------- 8b. PLOT FLUXO OMNIDIRECIONAL - VAP-B ---------
fig, ax = plt.subplots(figsize=(12, 4))

# Converter grid de tempo para datetime
T_grid_dt_vapB = np.array([dt.datetime.utcfromtimestamp(t*86400) for t in time_grid_vapB])

# Eixo y: L* real
L_grid_plot_vapB = L_grid_vapB

# Evitar log10 de zero ou negativo
flux_plot_vapB = np.where(flux_interp_vapB > 0, flux_interp_vapB, np.nan)

# Plot usando pcolormesh
pcm = ax.pcolormesh(
    T_grid_dt_vapB,
    L_grid_plot_vapB,
    np.log10(flux_plot_vapB),
    shading='gouraud',
    cmap='viridis'
)

ax.set_ylabel('L* [R_E]')
ienergy = indices[1]  # índice do canal 2.1 MeV
ax.set_title(f'REPT FEDU VAP B Omnidirectional Flux (Energy ≈ {energy_all_vapB[ienergy]:.2f} MeV)')

# Limites do eixo Y
ax.set_ylim(2.5, 5.5)
# Limites do eixo X
ax.set_xlim(x_start, x_end)

# Formatação do eixo X
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Colorbar
cbar = fig.colorbar(pcm, ax=ax)
cbar.set_label(r'$\log_{10} \mathrm{(Flux\ [cm^{-2}\,s^{-1}\,sr^{-1}\,MeV^{-1}] )}$', fontsize=12)

plt.show()



# %% ---------------------------- 9a. FLUXOS EM L* ≈ 5R_E (FAIXA) VAP A + SMOOTH ---------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapA = (Lstar_all_vapA >= (L_target - delta_L)) & (Lstar_all_vapA <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapA = epochs_dt_vapA[mask_L5_vapA]

# Fluxos brutos
flux_raw_vapA = {
    "1.8 MeV": flux_omni_1p8_vapA[mask_L5_vapA],
    "2.1 MeV": flux_omni_2p1_vapA[mask_L5_vapA],
    "2.6 MeV": flux_omni_2p6_vapA[mask_L5_vapA],
}

# -------------------- Suavização gaussiana no domínio log ------------------------
def smooth_gaussian_log(y, sigma=0.7):
    y = np.array(y, float)
    y[y <= 0] = np.nan
    logy = np.log10(y)
    logy_s = gaussian_filter1d(logy, sigma=sigma, mode='nearest')
    return 10**logy_s

# Aplicação da suavização
flux_smooth_vapA = {label: smooth_gaussian_log(f, sigma=0.7) for label, f in flux_raw_vapA.items()}

# ----------------------------- PLOT ---------------------------------------------
plt.figure(figsize=(12, 4))

colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

for label, f in flux_smooth_vapA.items():
    plt.plot(time_L5_vapA, f, marker='o', linestyle='-', label=label, color=colors[label])

plt.yscale('log')
plt.xlabel('Time')
plt.ylabel('Flux Omnidirectional [cm^-2 s^-1 sr^-1 MeV^-1]')
plt.title(f'REPT FEDU VAP A Flux at L* ≈ {L_target} R_E (Gaussian Smoothed)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# %% ---------------------------- 9b. FLUXOS EM L* ≈ 5R_E (FAIXA) VAP B + SMOOTH ---------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapB = (Lstar_all_vapB >= (L_target - delta_L)) & (Lstar_all_vapB <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapB = epochs_dt_vapB[mask_L5_vapB]

# Fluxos brutos
flux_raw_vapB = {
    "1.8 MeV": flux_omni_1p8_vapB[mask_L5_vapB],
    "2.1 MeV": flux_omni_2p1_vapB[mask_L5_vapB],
    "2.6 MeV": flux_omni_2p6_vapB[mask_L5_vapB],
}

# -------------------- Suavização gaussiana no domínio log com interpolação ------------------------

def smooth_gaussian_log_fill(y, sigma=0.7):
    y = np.array(y, float)
    y[y <= 0] = np.nan
    
    # Interpolação linear para preencher NaNs antes do filtro
    nans = np.isnan(y)
    if np.any(nans):
        y[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), y[~nans])
    
    logy = np.log10(y)
    logy_s = gaussian_filter1d(logy, sigma=sigma, mode='nearest')
    return 10**logy_s

# Aplicação da suavização
flux_smooth_vapB = {label: smooth_gaussian_log_fill(f, sigma=0.7) for label, f in flux_raw_vapB.items()}

# ----------------------------- PLOT ---------------------------------------------

colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

plt.figure(figsize=(12, 4))
for label, f in flux_smooth_vapB.items():
    plt.plot(time_L5_vapB, f, marker='o', linestyle='-', label=label, color=colors[label])

plt.yscale('log')
plt.xlabel('Time')
plt.ylabel('Flux Omnidirectional [cm^-2 s^-1 sr^-1 MeV^-1]')
plt.title(f'REPT FEDU VAP B Flux at L* ≈ {L_target} R_E (Gaussian Smoothed with Fill)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# %% ---------------------------- 10a. FIGURA COM 2 SUBPLOTS VAP A -------------------------

fig = plt.figure(figsize=(14, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.1)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

# ---------------- Painel a: Fluxo Omnidirecional ----------------
T_grid_dt_vapA = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapA])
pcm = ax1.pcolormesh(
    T_grid_dt_vapA,
    L_grid_vapA,
    np.log10(np.where(flux_interp_vapA > 0, flux_interp_vapA, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax1.set_ylabel('$L* [R_E]$')
ax1.set_ylim(2.5, 5.5)
ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

# Colocar "(a)" no canto superior esquerdo
ax1.text(0.01, 0.95, '(a) $VAP A$ $2.1 MeV$', transform=ax1.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar
cax = fig.add_axes([0.92, 0.5133, 0.02, 0.35])
cbar = fig.colorbar(pcm, cax=cax)
cbar.set_label(r'$\log_{10}$(Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$])', fontsize=12)


# ---------------- Painel b: Fluxo para L* fixo ----------------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapA = (Lstar_all_vapA >= (L_target - delta_L)) & (Lstar_all_vapA <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapA = epochs_dt_vapA[mask_L5_vapA]

# Fluxos brutos
flux_raw_vapA = {
    "1.8 MeV": flux_omni_1p8_vapA[mask_L5_vapA],
    "2.1 MeV": flux_omni_2p1_vapA[mask_L5_vapA],
    "2.6 MeV": flux_omni_2p6_vapA[mask_L5_vapA],
}

# -------------------- Suavização gaussiana no domínio log com interpolação ------------------------

def smooth_gaussian_log_fill(y, sigma=0.7):
    y = np.array(y, float)
    y[y <= 0] = np.nan
    
    # Interpolação linear para preencher NaNs antes do filtro
    nans = np.isnan(y)
    if np.any(nans):
        y[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), y[~nans])
    
    logy = np.log10(y)
    logy_s = gaussian_filter1d(logy, sigma=sigma, mode='nearest')
    return 10**logy_s

# Aplicação da suavização
flux_smooth_vapA = {label: smooth_gaussian_log_fill(f, sigma=0.7) for label, f in flux_raw_vapA.items()}


colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

for label, f in flux_smooth_vapA.items():
    ax2.plot(time_L5_vapA, f, marker='o', linestyle='-', label=label, color=colors[label])

ax2.set_yscale('log')
ax2.set_xlabel('Time')
ax2.set_ylabel(r'Flux [$\mathrm{cm^{-2}\ s^{-1}\ sr^{-1}\ MeV^{-1}}$]')
ax2.grid(True)

# Colocar "(b)" no canto superior esquerdo
ax2.text(0.01, 0.95, '(b) $VAP A$ $L* = 5 R_E$', transform=ax2.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Legenda externa
leg_ax = fig.add_axes([0.92, 0.15, 0.05, 0.35])
leg_ax.set_axis_off()
for label, col in colors.items():
    leg_ax.plot([], [], '.-', color=col, label=label)
leg = leg_ax.legend(loc='center', frameon=False)

# Formatação do eixo X
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Caminho completo do arquivo
full_path = r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\REPT_A_flux_subplots.png"

# Salvar a figura
fig.savefig(full_path, dpi=300, bbox_inches='tight')

plt.show()



# %% ---------------------------- 10b. FIGURA COM 2 SUBPLOTS VAP B -------------------------

fig = plt.figure(figsize=(14, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.1)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

# ---------------- Painel a: Fluxo Omnidirecional ----------------
T_grid_dt_vapB = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapB])
pcm = ax1.pcolormesh(
    T_grid_dt_vapB,
    L_grid_vapB,
    np.log10(np.where(flux_interp_vapB > 0, flux_interp_vapB, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax1.set_ylabel('$L* [R_E]$')
ax1.set_ylim(2.5, 5.5)
ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

# Colocar "(a)" no canto superior esquerdo
ax1.text(0.01, 0.95, '(a) $VAP B$ $2.1 MeV$', transform=ax1.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar
cax = fig.add_axes([0.92, 0.5133, 0.02, 0.35])
cbar = fig.colorbar(pcm, cax=cax)
cbar.set_label(r'$\log_{10}$(Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$])', fontsize=12)


# ---------------- Painel b: Fluxo para L* fixo ----------------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapB = (Lstar_all_vapB >= (L_target - delta_L)) & (Lstar_all_vapB <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapB = epochs_dt_vapB[mask_L5_vapB]

# Fluxos brutos
flux_raw_vapB = {
    "1.8 MeV": flux_omni_1p8_vapB[mask_L5_vapB],
    "2.1 MeV": flux_omni_2p1_vapB[mask_L5_vapB],
    "2.6 MeV": flux_omni_2p6_vapB[mask_L5_vapB],
}

# -------------------- Suavização gaussiana no domínio log com interpolação ------------------------

def smooth_gaussian_log_fill(y, sigma=0.7):
    y = np.array(y, float)
    y[y <= 0] = np.nan
    
    # Interpolação linear para preencher NaNs antes do filtro
    nans = np.isnan(y)
    if np.any(nans):
        y[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), y[~nans])
    
    logy = np.log10(y)
    logy_s = gaussian_filter1d(logy, sigma=sigma, mode='nearest')
    return 10**logy_s

# Aplicação da suavização
flux_smooth_vapB = {label: smooth_gaussian_log_fill(f, sigma=0.7) for label, f in flux_raw_vapB.items()}

colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

for label, f in flux_smooth_vapB.items():
    ax2.plot(time_L5_vapB, f, marker='o', linestyle='-', label=label, color=colors[label])

ax2.set_yscale('log')
ax2.set_xlabel('Time')
ax2.set_ylabel(r'Flux [$\mathrm{cm^{-2}\ s^{-1}\ sr^{-1}\ MeV^{-1}}$]')
ax2.grid(True)

# Colocar "(b)" no canto superior esquerdo
ax2.text(0.01, 0.95, '(b) $VAP B$ $L* = 5 R_E$', transform=ax2.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Legenda externa
leg_ax = fig.add_axes([0.92, 0.15, 0.05, 0.35])
leg_ax.set_axis_off()
for label, col in colors.items():
    leg_ax.plot([], [], '.-', color=col, label=label)
leg = leg_ax.legend(loc='center', frameon=False)

# Formatação do eixo X
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Caminho completo do arquivo
full_path = r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\REPT_B_flux_subplots.png"

# Salvar a figura
fig.savefig(full_path, dpi=300, bbox_inches='tight')

plt.show()



# %% ---------------------------- 11. FIGURA COM 4 SUBPLOTS VAP A e B -------------------------

fig = plt.figure(figsize=(14, 18))
gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.15)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)
ax3 = fig.add_subplot(gs[2], sharex=ax1)
ax4 = fig.add_subplot(gs[3], sharex=ax1)

# ---------------- VAP-A ----------------
# ---------------- Painel a: Fluxo Omnidirecional ----------------
T_grid_dt_vapA = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapA])
pcm_vapA = ax1.pcolormesh(
    T_grid_dt_vapA,
    L_grid_vapA,
    np.log10(np.where(flux_interp_vapA > 0, flux_interp_vapA, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax1.set_ylabel('$L* [R_E]$')
ax1.set_ylim(2.5, 5.5)
ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

# Colocar "(a)" no canto superior esquerdo
ax1.text(0.01, 0.95, '(a) $VAP A$ $2.1 MeV$', transform=ax1.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar alinhado
left, bottom, width, height = ax1.get_position().bounds
cax_vapA = fig.add_axes([left + width + 0.01, bottom, 0.02, height])
cbar_vapA = fig.colorbar(pcm_vapA, cax=cax_vapA)
cbar_vapA.set_label(r'$\log_{10}$(Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$])', fontsize=12)



# ---------------- VAP-A ----------------
# ---------------- Painel b: Fluxo para L* fixo ----------------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapA = (Lstar_all_vapA >= (L_target - delta_L)) & (Lstar_all_vapA <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapA = epochs_dt_vapA[mask_L5_vapA]

# Fluxos brutos
flux_raw_vapA = {
    "1.8 MeV": flux_omni_1p8_vapA[mask_L5_vapA],
    "2.1 MeV": flux_omni_2p1_vapA[mask_L5_vapA],
    "2.6 MeV": flux_omni_2p6_vapA[mask_L5_vapA],
}

# -------------------- Suavização gaussiana no domínio log com interpolação ------------------------

def smooth_gaussian_log_fill_vapA(y, sigma=0.7):
    y_vapA = np.array(y, float)
    y_vapA[y_vapA <= 0] = np.nan
    
    # Interpolação linear para preencher NaNs antes do filtro
    nans_vapA = np.isnan(y_vapA)
    if np.any(nans_vapA):
        y_vapA[nans_vapA] = np.interp(np.flatnonzero(nans_vapA), np.flatnonzero(~nans_vapA), y_vapA[~nans_vapA])
    
    logy_vapA = np.log10(y_vapA)
    logy_s_vapA = gaussian_filter1d(logy_vapA, sigma=sigma, mode='nearest')
    return 10**logy_s_vapA

# Aplicação da suavização
flux_smooth_vapA = {label: smooth_gaussian_log_fill_vapA(f, sigma=0.7) for label, f in flux_raw_vapA.items()}

colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

for label, f in flux_smooth_vapA.items():
    ax2.plot(time_L5_vapA, f, marker='o', linestyle='-', label=label, color=colors[label])

ax2.set_yscale('log')
ax2.set_xlabel('Time')
ax2.set_ylabel(r'Flux [$\mathrm{cm^{-2}\ s^{-1}\ sr^{-1}\ MeV^{-1}}$]')
ax2.grid(True)

# Colocar "(b)" no canto superior esquerdo
ax2.text(0.01, 0.95, '(b) $VAP A$ $L* = 5 R_E$', transform=ax2.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Legenda alinhada
left, bottom, width, height = ax2.get_position().bounds
leg_ax_vapA = fig.add_axes([left + width + 0.01, bottom, 0.05, height])
leg_ax_vapA.set_axis_off()
for label, col in colors.items():
    leg_ax_vapA.plot([], [], '.-', color=col, label=label)
leg_vapA = leg_ax_vapA.legend(loc='center', frameon=False)

# Formatação do eixo X
ax2.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax2.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


# ---------------- VAP-B ----------------
# ---------------- Painel c: Fluxo Omnidirecional ----------------

T_grid_dt_vapB = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapB])
pcm_vapB = ax3.pcolormesh(
    T_grid_dt_vapB,
    L_grid_vapB,
    np.log10(np.where(flux_interp_vapB > 0, flux_interp_vapB, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax3.set_ylabel('$L* [R_E]$')
ax3.set_ylim(2.5, 5.5)
ax3.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax3.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

# Colocar "(c)" no canto superior esquerdo
ax3.text(0.01, 0.95, '(c) $VAP B$ $2.1 MeV$', transform=ax3.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')


# Colorbar alinhado
left, bottom, width, height = ax3.get_position().bounds
cax_vapB = fig.add_axes([left + width + 0.01, bottom, 0.02, height])
cbar_vapB = fig.colorbar(pcm_vapB, cax=cax_vapB)
cbar_vapB.set_label(r'$\log_{10}$(Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$])', fontsize=12)


# ---------------- Painel d: Fluxo para L* fixo ----------------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5_vapB = (Lstar_all_vapB >= (L_target - delta_L)) & (Lstar_all_vapB <= (L_target + delta_L))

# Tempo correspondente
time_L5_vapB = epochs_dt_vapB[mask_L5_vapB]

# Fluxos brutos
flux_raw_vapB = {
    "1.8 MeV": flux_omni_1p8_vapB[mask_L5_vapB],
    "2.1 MeV": flux_omni_2p1_vapB[mask_L5_vapB],
    "2.6 MeV": flux_omni_2p6_vapB[mask_L5_vapB],
}

# -------------------- Suavização gaussiana no domínio log com interpolação ------------------------

def smooth_gaussian_log_fill_vapB(y, sigma=0.7):
    y_vapB = np.array(y, float)
    y_vapB[y_vapB <= 0] = np.nan
    
    # Interpolação linear para preencher NaNs antes do filtro
    nans_vapB = np.isnan(y_vapB)
    if np.any(nans_vapB):
        y_vapB[nans_vapB] = np.interp(np.flatnonzero(nans_vapB), np.flatnonzero(~nans_vapB), y_vapB[~nans_vapB])
    
    logy_vapB = np.log10(y_vapB)
    logy_s_vapB = gaussian_filter1d(logy_vapB, sigma=sigma, mode='nearest')
    return 10**logy_s_vapB
# Aplicação da suavização
flux_smooth_vapB = {label: smooth_gaussian_log_fill_vapB(f, sigma=0.7) for label, f in flux_raw_vapB.items()}

colors = {
    "1.8 MeV": "blue",
    "2.1 MeV": "red",
    "2.6 MeV": "green",
}

for label, f in flux_smooth_vapB.items():
    ax4.plot(time_L5_vapB, f, marker='o', linestyle='-', label=label, color=colors[label])

ax4.set_yscale('log')
ax4.set_xlabel('Time')
ax4.set_ylabel(r'Flux [$\mathrm{cm^{-2}\ s^{-1}\ sr^{-1}\ MeV^{-1}}$]')
ax4.grid(True)

# Colocar "(b)" no canto superior esquerdo
ax4.text(0.01, 0.95, '(d) $VAP B$ $L* = 5 R_E$', transform=ax4.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Legenda alinhada
left, bottom, width, height = ax4.get_position().bounds
leg_ax_vapB = fig.add_axes([left + width + 0.01, bottom, 0.05, height])
leg_ax_vapB.set_axis_off()
for label, col in colors.items():
    leg_ax_vapB.plot([], [], '.-', color=col, label=label)
leg_vapB = leg_ax_vapB.legend(loc='center', frameon=False)

# Formatação do eixo X
ax4.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Caminho completo do arquivo
full_path = r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\REPT_A_B_flux_subplots.png"

# Salvar a figura
fig.savefig(full_path, dpi=300, bbox_inches='tight')

plt.show()






# %%
