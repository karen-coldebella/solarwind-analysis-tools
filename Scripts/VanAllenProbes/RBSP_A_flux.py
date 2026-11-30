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


# %% ---------------------------- 2. CAMINHO -------------------------
caminho_vapA = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_A'


# %% ---------------------------- 3. LISTAR E FILTRAR ARQUIVOS ------

# Arquivos seguem o padrão: rbspa_rel03_ect-rept-sci-l3_YYYYMMDD_v5.0.1.cdf
arquivos = sorted([f for f in os.listdir(caminho_vapA) if f.endswith('.cdf')])

# Função para extrair a data (YYYYMMDD) do nome do arquivo
def extrair_data(nome_arquivo):
    m = re.search(r'(\d{8})', nome_arquivo)
    if m:
        return dt.datetime.strptime(m.group(1), '%Y%m%d')
    else:
        return None

# Filtrar arquivos dentro do intervalo desejado
arquivos_filtrados = []
for f in arquivos:
    data_f = extrair_data(f)
    if data_f and start_time.date() <= data_f.date() <= end_time.date():
        arquivos_filtrados.append(f)

print(f"Arquivos selecionados ({len(arquivos_filtrados)}):")
for f in arquivos_filtrados:
    print(" -", f)



# %% ---------------------------- 4. ABRIR E CONCATENAR DADOS ---------------------

# Listas para armazenar os dados diários
epochs_all = []
Lstar_all  = []
flux_all   = []
energy_all = []
alpha_all  = []

for i, nome_arq in enumerate(arquivos_filtrados):
    caminho_arquivo = os.path.join(caminho_vapA, nome_arq)
    cdf = cdflib.CDF(caminho_arquivo)
    
    # Ler variáveis principais
    epoch = cdf['Epoch'][:]          # Tempo
    Lstar = cdf['L_star'][:]         # Roederer L*
    flux  = cdf['FEDU'][:]           # Fluxo diferencial (time × pitch × energy)
    energy = cdf['FEDU_Energy'][:]   # Energias
    alpha  = cdf['FEDU_Alpha'][:]    # Ângulos de pitch

    # Armazenar nas listas
    epochs_all.append(epoch)
    Lstar_all.append(Lstar)
    flux_all.append(flux)
    energy_all.append(energy)
    alpha_all.append(alpha)

# Concatenar ao longo do tempo
epochs_all = np.concatenate(epochs_all)
Lstar_all  = np.concatenate(Lstar_all)
flux_all   = np.concatenate(flux_all)
energy_all = np.concatenate(energy_all)
alpha_all  = np.concatenate(alpha_all)

# Converter tempo para datetime nativo
epochs_dt = cdflib.cdfepoch.to_datetime(epochs_all)

# Conferir shapes e informações
print("Dados concatenados com sucesso!")
print(" - Epochs:", len(epochs_dt))
print(" - Lstar :", Lstar_all.shape)
print(" - Flux  :", flux_all.shape)
print(" - Energy:", energy_all.shape)
print(" - Alpha :", alpha_all.shape)

print(f"Período total: {epochs_dt[0]} → {epochs_dt[-1]}")

#%% ---------------------------- 5. LIMPAR DADOS ---------------------

# Garantir tipo float, necessário para armazenar NaN
flux_all = flux_all.astype(float)

# Valores espúrios típicos no REPT (ex.: -1e31, -1e30)
limiar_espurio = -1e25

# Substituir valores espúrios por NaN
flux_all[flux_all < limiar_espurio] = np.nan

# Substituir valores fora do intervalo físico por NaN
Lstar_all[(Lstar_all < 0.1) | (Lstar_all > 8.0)] = np.nan



# %% ---------------------------- 6. CÁLCULO DO FLUXO OMNIDIRECTIONAL ------
# Mostrar todos os canais de energia disponíveis
print("Canais de energia disponíveis (MeV):")
for i, e in enumerate(energy_all):
    print(f"Índice {i}: {e:.2f} MeV")

# Energias desejadas
target_energies = [1.80, 2.10, 2.60, 3.40]

# Encontrar índices dos canais mais próximos
indices = [np.argmin(np.abs(energy_all - E)) for E in target_energies]

# Mostrar seleção
print("Canais selecionados:")
for E, idx in zip(target_energies, indices):
    print(f"{E:.2f} MeV → {energy_all[idx]:.2f} MeV (índice {idx})")

# Criar variáveis separadas para cada canal de energia
flux_omni_1p8 = np.nanmean(flux_all[:, :, indices[0]], axis=1)  # 1.80 MeV
flux_omni_2p1 = np.nanmean(flux_all[:, :, indices[1]], axis=1)  # 2.10 MeV
flux_omni_2p6 = np.nanmean(flux_all[:, :, indices[2]], axis=1)  # 2.60 MeV
flux_omni_3p4 = np.nanmean(flux_all[:, :, indices[3]], axis=1)  # 3.40 MeV




# %% ---------------------------- 7. GRID (time × L*) ------------------------

# Converter epochs para float em dias desde 1970
time_float = (epochs_dt - np.datetime64('1970-01-01T00:00:00Z')) / np.timedelta64(1, 'D')

# Filtrar apenas pontos válidos
valid = np.isfinite(flux_omni_2p1) & np.isfinite(Lstar_all)
time_valid = time_float[valid]
L_valid = Lstar_all[valid]
flux_valid = flux_omni_2p1[valid]

# Grid de L* fixo
L_min, L_max, dL = 1.7, 6, 0.01
L_grid = np.arange(L_min, L_max + dL, dL)

# Grid de tempo fixo (0.1 h)
dt_hours = 0.01
dt_days = dt_hours / 24
time_grid = np.arange(time_valid.min(), time_valid.max(), dt_days)

# Escalar variáveis para 0..1
time_scaled = (time_valid - time_valid.min()) / (time_valid.max() - time_valid.min())
L_scaled = (L_valid - L_valid.min()) / (L_valid.max() - L_valid.min())
time_grid_scaled = (time_grid - time_valid.min()) / (time_valid.max() - time_valid.min())
L_grid_scaled = (L_grid - L_valid.min()) / (L_valid.max() - L_valid.min())

# Criar meshgrid alvo
T_grid_mesh, L_grid_mesh = np.meshgrid(time_grid_scaled, L_grid_scaled)

# Interpolação linear
flux_interp = griddata(
    points=np.column_stack([time_scaled, L_scaled]),
    values=flux_valid,
    xi=(T_grid_mesh, L_grid_mesh),
    method='linear',
    fill_value=np.nan
)

print("Interpolação concluída!")
print("Formato do grid:", flux_interp.shape)


# %% ---------------------------- 8. PLOT FLUXO OMNIDIRECIONAL ---------
fig, ax = plt.subplots(figsize=(12, 4))

# Converter grid de tempo para datetime
T_grid_dt = np.array([dt.datetime.utcfromtimestamp(t*86400) for t in time_grid])

# Eixo y: L* real
L_grid_plot = L_grid

# Evitar log10 de zero ou negativo
flux_plot = np.where(flux_interp > 0, flux_interp, np.nan)

# Plot usando pcolormesh
pcm = ax.pcolormesh(
    T_grid_dt,
    L_grid_plot,
    np.log10(flux_plot),
    shading='gouraud',
    cmap='viridis'
)


ax.set_ylabel('L* [R_E]')
ienergy = indices[1]  # índice do canal 2.1 MeV
ax.set_title(f'REPT FEDU Omnidirectional Flux (Energy ≈ {energy_all[ienergy]:.2f} MeV)')


# Limitar eixo Y de 3 a 6 R_E
ax.set_ylim(2.5, 5.5)
#ax.set_xlim(T_grid_dt[0], T_grid_dt[-1])
# Limites desejados do plot (ex.: 1º de outubro 12:00 até 2 de outubro 18:00)
x_start = np.datetime64(dt.datetime(2013, 10, 1, 12, 0))
x_end   = np.datetime64(dt.datetime(2013, 10, 3, 12, 0))

# Definir limites do eixo x
ax.set_xlim(x_start, x_end)

# Formatação do eixo x
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()

# Colorbar
cbar = fig.colorbar(pcm, ax=ax)
cbar.set_label('log10(Flux [cm^-2 s^-1 sr^-1 MeV^-1])')

plt.show()


# %% ---------------------------- 9. FLUXOS EM L* ≈ 5R_E (FAIXA) ---------
L_target = 5.0
delta_L = 0.001  # faixa de ±0.01 R_E

# Criar máscara para L* próximo de 5 R_E
mask_L5 = (Lstar_all >= (L_target - delta_L)) & (Lstar_all <= (L_target + delta_L))

# Selecionar fluxos válidos nessa faixa
flux_1p8_L5 = flux_omni_1p8[mask_L5]
flux_2p1_L5 = flux_omni_2p1[mask_L5]
flux_2p6_L5 = flux_omni_2p6[mask_L5]

# Tempo correspondente
time_L5 = epochs_dt[mask_L5]

# Plot
plt.figure(figsize=(12, 4))
plt.plot(time_L5, flux_1p8_L5, marker='o', linestyle='-', label='1.8 MeV', color='red')
plt.plot(time_L5, flux_2p1_L5, marker='o', linestyle='-', label='2.1 MeV', color='blue')
plt.plot(time_L5, flux_2p6_L5, marker='o', linestyle='-', label='2.6 MeV', color='green')

plt.yscale('log')
plt.xlabel('Time')
plt.ylabel('Flux Omnidirectional [cm^-2 s^-1 sr^-1 MeV^-1]')
plt.title(f'REPT FEDU Flux at L* ≈ {L_target} R_E')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()




# %% ---------------------------- 10. CRIAR FIGURA COM SUBPLOTS (CORRIGIDO) ---------
fig = plt.figure(figsize=(14, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.1)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

# ---------------- Painel a: Fluxo Omnidirecional ----------------
T_grid_dt = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid])
pcm = ax1.pcolormesh(
    T_grid_dt,
    L_grid,
    np.log10(np.where(flux_interp > 0, flux_interp, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax1.set_ylabel('L* [R_E]')
ax1.set_ylim(2.5, 5.5)
ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

# Colocar "(a)" no canto superior esquerdo
ax1.text(0.01, 0.95, '(a) $2.1 MeV$', transform=ax1.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar
cax = fig.add_axes([0.92, 0.5133, 0.02, 0.35])
cbar = fig.colorbar(pcm, cax=cax)
cbar.set_label(r'$\log_{10}$(Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$])', fontsize=12)

# ---------------- Painel b: Fluxo para L* fixo ----------------
L_target = 5.0
delta_L = 0.001
mask_L5 = (Lstar_all >= (L_target - delta_L)) & (Lstar_all <= (L_target + delta_L))

flux_1p8_L5 = flux_omni_1p8[mask_L5]
flux_2p1_L5 = flux_omni_2p1[mask_L5]
flux_2p6_L5 = flux_omni_2p6[mask_L5]
time_L5 = epochs_dt[mask_L5]

colors = ['r', 'b', 'k']
flux_list = [flux_1p8_L5, flux_2p1_L5, flux_2p6_L5]

for i, flux_plot in enumerate(flux_list):
    ax2.semilogy(time_L5, flux_plot, '.-', color=colors[i], label=f'{target_energies[i]:.2f} MeV')

ax2.set_ylabel(r'Flux [$\mathrm{cm^{-2}\,s^{-1}\,sr^{-1}\,MeV^{-1}}$]', fontsize=12)
ax2.set_xlabel('Time')
ax2.grid(True, which='both', linestyle='--', alpha=0.5)

# Colocar "(b)" no canto superior esquerdo
ax2.text(0.01, 0.95, '(b) $L* = 5 R_E$', transform=ax2.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Legenda externa
leg_ax = fig.add_axes([0.92, 0.15, 0.05, 0.35])
leg_ax.axis('off')
for i, lbl in enumerate([f'{e:.2f} MeV' for e in target_energies[:3]]):
    leg_ax.plot([], [], '.-', color=colors[i], label=lbl)
leg_ax.legend(loc='center', frameon=False)

# Formatação do eixo X
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()



# Caminho completo do arquivo
full_path = r"C:\Users\karen\Programas\solarwind-analysis-tools\Figures\REPT_flux_subplots.png"

# Salvar a figura
fig.savefig(full_path, dpi=300, bbox_inches='tight')

plt.show()








# %% ---------------------------- FLUXO EM L* ≈ 5 PARA 3 ENERGIAS (INTERPOLADO) -------------------------

energias_alvo = [1.8, 2.10, 2.6]   # MeV
cores = ['tab:blue', 'tab:red', 'tab:green']  # opcional

# Vamos armazenar resultados para plot
series_tempo = []
series_fluxo = []
series_rótulos = []

# Índice L* mais próximo de 5 RE no grid
L_target = 5.0
iL = np.argmin(np.abs(L_grid - L_target))
print(f"L* selecionado = {L_grid[iL]:.2f} (índice {iL})")

# Converter eixo de tempo do grid interpolado a datetime
T_grid_dt_interp = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid])

for E, cor in zip(energias_alvo, cores):

    # ---------------- Selecionar canal de energia ----------------
    idx_E = np.argmin(np.abs(energy_all - E))
    print(f"Canal {E} MeV → {energy_all[idx_E]:.3f} MeV (índice {idx_E})")

    # Extrair fluxo em todas as combinações (tempo × pitch)
    flux_energy = flux_all[:, :, idx_E]

    # Calcular fluxo omnidirecional
    flux_omni_E = np.nanmean(flux_energy, axis=1)

    # Filtrar pontos válidos
    valid_E = np.isfinite(flux_omni_E) & np.isfinite(Lstar_all)
    t_valid_E = time_float[valid_E]
    L_valid_E = Lstar_all[valid_E]
    f_valid_E = flux_omni_E[valid_E]

    # Escalar variáveis para interpolação no mesmo domínio
    t_scaled_E = (t_valid_E - time_valid.min()) / (time_valid.max() - time_valid.min())
    L_scaled_E = (L_valid_E - L_valid.min()) / (L_valid.max() - L_valid.min())

    # Interpolar neste canal no grid global
    flux_interp_E = griddata(
        points=np.column_stack([t_scaled_E, L_scaled_E]),
        values=f_valid_E,
        xi=(T_grid_mesh, L_grid_mesh),
        method='linear',
        fill_value=np.nan
    )

    # Extrair a curva para L* = 5
    fluxo_L5 = flux_interp_E[iL, :]

    # Guardar
    series_tempo.append(T_grid_dt_interp)
    series_fluxo.append(fluxo_L5)
    series_rótulos.append(f"{energy_all[idx_E]:.2f} MeV")

# ---------------------------- PLOT FINAL ----------------------------

fig, ax = plt.subplots(figsize=(12, 4))

for tempo, fluxo, label, cor in zip(series_tempo, series_fluxo, series_rótulos, cores):
    ax.plot(tempo, fluxo, 'o-', label=label, markersize=2)

ax.set_title("Omnidirectional Electron Flux at L* = 5 R$_E$")
ax.set_ylabel("Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]")
ax.set_xlabel("Time (UTC)")

ax.set_yscale("log")  # log faz sentido aqui
ax.legend()
ax.grid(True)

# Limites de tempo iguais ao seu plot anterior:
ax.set_xlim(x_start, x_end)

plt.show()



# %% ---------------------------- FLUXOS EM L* ≈ 5R_E (SMOOTH GAUSSIAN) ---------

L_target = 5.0
delta_L = 0.001  # faixa estreita ao redor de L*=5

# Criar máscara para L* próximo de 5 R_E
mask_L5 = (Lstar_all >= (L_target - delta_L)) & (Lstar_all <= (L_target + delta_L))

# Tempo correspondente
time_L5 = epochs_dt[mask_L5]

# Fluxos brutos
flux_raw = {
    "1.8 MeV": flux_omni_1p8[mask_L5],
    "2.1 MeV": flux_omni_2p1[mask_L5],
    "2.6 MeV": flux_omni_2p6[mask_L5],
}

# -------------------- Suavização gaussiana no domínio log ------------------------
def smooth_gaussian_log(y, sigma=1.0):
    y = np.array(y, float)
    y[y <= 0] = np.nan
    logy = np.log10(y)
    logy_s = gaussian_filter1d(logy, sigma=sigma, mode='nearest')
    return 10**logy_s

# Aplicação da suavização (suave e estável)
flux_smooth = {label: smooth_gaussian_log(f, sigma=1.0) for label, f in flux_raw.items()}

# ----------------------------- PLOT ---------------------------------------------
plt.figure(figsize=(12, 4))

for label, f in flux_smooth.items():
    plt.plot(time_L5, f, marker='o', linestyle='-', label=label)

plt.yscale('log')
plt.xlabel('Time')
plt.ylabel('Flux Omnidirectional [cm^-2 s^-1 sr^-1 MeV^-1]')
plt.title(f'REPT FEDU Flux at L* ≈ {L_target} R_E (Gaussian Smoothed)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
