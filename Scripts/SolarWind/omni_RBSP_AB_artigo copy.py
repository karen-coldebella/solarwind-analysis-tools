"""
Análise e plot de dados OMNI Web e Van Allen Probes (CDF)
https://cdaweb.gsfc.nasa.gov/

Este script realiza:

1. Leitura de dados OMNI Web (CDF) e das sondas VAP A e VAP B contendo:
   - Índices geomagnéticos: SYMH, AE
   - Parâmetros do vento solar: Vp, Np, Tp, Pdyn
   - Campo magnético: Bx, By, Bz, Btotal
   - Beta do plasma (β)
   - Fluxos de elétrons do instrumento REPT a bordo das sondas VAP A e VAP B

2. Tratamento dos dados:
   - Substituição de valores inválidos
   - Interpolação polinomial para pequenos gaps
   - Remoção de NaNs remanescentes

3. Cálculos adicionais:
   - PVI (Partial Variance of Increments) a partir de Btotal
   - Posição da magnetopausa (Rmp) pelo modelo de Shue et al., 1998
   - Cálculo do fluxo omnidirecional
   -Criação de grades regulares de tempo x L* via interpolação

4. Criação de gráficos:
   - 1 painéis empilhados com os parâmetros tratados e calculados
   - Escala logarítmica para β com suavização
   - Grid, ticks e formatação customizados para todos os painéis

5. Salvamento da figura final em pasta especificada.

Autor: Karen Ferreira  
Data: Novembro de 2025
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
from datetime import datetime
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import matplotlib.ticker as mticker
from matplotlib.ticker import FuncFormatter




# %% ---------------------------- 1. INTERVALO DE TEMPO --------------
start_time = datetime(2013, 10, 1, 18, 0)
end_time = datetime(2013, 10, 3, 3, 0)


# %% ---------------------------- 2. CAMINHO E ARQUIVOS --------------
caminho_arquivo_omni = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\OMNI'
arquivo_omni = 'omni_hro_1min_20131001_v01.cdf'
caminho_arquivo_omni = os.path.join(caminho_arquivo_omni, arquivo_omni)

caminho_vapA = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_A\VAP_A_REPT'
caminho_vapB = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\VAP_B\VAP_B_REPT'


# %% ---------------------------- 3. ABRIR ARQUIVOS OMNI --------------
cdf_omni = cdflib.CDF(caminho_arquivo_omni)
# Exibir variáveis
print(cdf_omni.cdf_info().rVariables)
print(cdf_omni.cdf_info().zVariables)

# Extração de variáveis OMNI
epoch_raw_omni = cdf_omni.varget('Epoch')
epoch_omni = cdflib.cdfepoch.to_datetime(epoch_raw_omni)
epoch_np_omni = np.array(epoch_omni, dtype='datetime64[ns]')
SYMH_index = cdf_omni.varget('SYM_H')
AE_index = cdf_omni.varget('AE_INDEX')
flow_speed = cdf_omni.varget('flow_speed')
proton_density = cdf_omni.varget('proton_density')
temperature = cdf_omni.varget('T')
beta_plasma = cdf_omni.varget('Beta')
dynamic_pressure = cdf_omni.varget('Pressure')
Bz = cdf_omni.varget('BZ_GSE')
Bx = cdf_omni.varget('BX_GSE')
By = cdf_omni.varget('BY_GSE')
Btotal = cdf_omni.varget('F')

# Tratamento dos dados OMNI
fill_values = [-1.00e+31, 99999.898438, 999.98999, 9999999.0, 9.999, 9999.990234, 99.9900]  # adiciona o novo valor que aparece
def clean_data(array):
    for val in fill_values:
        array = np.where(np.isclose(array, val, atol=1e-5), np.nan, array)
    return array

# Limpar dados espúrios OMNI
SYMH_index = clean_data(SYMH_index)
AE_index = clean_data(AE_index)
flow_speed = clean_data(flow_speed)
proton_density = clean_data(proton_density)
temperature = clean_data(temperature)
beta_plasma = clean_data(beta_plasma)
dynamic_pressure = clean_data(dynamic_pressure)
Bx = clean_data(Bx)
By = clean_data(By)
Bz = clean_data(Bz)
Btotal = clean_data(Btotal)

# Transformar dados tratados em DataFrame OMNI
df_omni = pd.DataFrame({
    'SYMH_index': SYMH_index,
    'AE_index': AE_index,
    'flow_speed': flow_speed,
    'proton_density': proton_density,
    'temperature': temperature,
    'beta_plasma': beta_plasma,
    'dynamic_pressure': dynamic_pressure,
    'Bx': Bx,
    'By': By,
    'Bz': Bz,
    'Btotal': Btotal,
}, index=pd.to_datetime(epoch_np_omni))

# Interpolação polinomial de 3ª ordem
# Limit=5 garante que apenas pequenos gaps (até 5 min) sejam preenchidos
df_omni = df_omni.interpolate(method='polynomial', order=3, limit=5)
# Remover possíveis NaNs restantes nas bordas (ou gaps muito grandes)
df_omni = df_omni.dropna(how='any')



# %% ---------------------------- 4. CÁLCULO DO PVI (Partial Variance of Increments) --------------
tau = 1  # intervalo temporal em minutos (ajustável)

# --- 1. Calcular incrementos vetoriais ΔBx, ΔBy, ΔBz ---
df_omni['dBx'] = df_omni['Bx'].shift(-tau) - df_omni['Bx']
df_omni['dBy'] = df_omni['By'].shift(-tau) - df_omni['By']
df_omni['dBz'] = df_omni['Bz'].shift(-tau) - df_omni['Bz']

# --- 2. Módulo do incremento vetorial |ΔB| ---
df_omni['delta_B_vec'] = np.sqrt(
    df_omni['dBx']**2 +
    df_omni['dBy']**2 +
    df_omni['dBz']**2
)

# --- 3. Média global ⟨|ΔB|²⟩ ---
mean_deltaB2 = np.nanmean(df_omni['delta_B_vec']**2)

# --- 4. PVI vetorial normalizado ---
df_omni['PVI'] = df_omni['delta_B_vec'] / np.sqrt(mean_deltaB2)



# %% ---------------------------- 5. CÁLCULO DA POSIÇÃO DA MAGNETOPAUSA (Shue et al., 1998) --------------
# Equação de Shue 1998: Rmp = (10.22 + 1.29 * tanh(0.184 * (Bz + 8.14))) * Pdyn^(-1/6.6)
df_omni['Rmp'] = (10.22 + 1.29 * np.tanh(0.184 * (df_omni['Bz'] + 8.14))) * (df_omni['dynamic_pressure'] ** (-1/6.6))




# %% ---------------------------- 6. FUNÇÃO PARA LISTAR E FILTRAR ARQUIVOS VAP ----------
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



# %% ---------------------------- 7. FUNÇÃO PARA ABRIR E CONCATENAR DADOS ----------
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



# %% ---------------------------- 8. LIMPAR DADOS VAP A-B ---------------------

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




# %% -------------------- 9. CÁLCULO DO FLUXO OMNIDIRECTIONAL VAP A-B------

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



# %% ---------------------------- 10.a. GRID (VAP-A: time × L*) ------------------------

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



# %% ---------------------------- 10.b. GRID (VAP-B: time × L*) ------------------------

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

# Suavização gaussiana no domínio log com interpolação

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

# Suavização gaussiana no domínio log com interpolação 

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






# %% ---------------------------- 12. GRÁFICOS OMNI --------------

# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index

fig, axs = plt.subplots(11, 1, figsize=(14, 20), sharex=True)
fig.subplots_adjust(hspace=0.01)


# SYMH_index
axs[0].plot(epoch, df_plot['SYMH_index'], color='black')
axs[0].set_ylabel('SYMH (nT)', fontsize=14)
axs[0].grid()
axs[0].tick_params(axis='both', labelsize=12)
axs[0].text(0.02, 0.85, '(a)', transform=axs[0].transAxes, fontsize=14, fontweight='bold')


# AE_index
axs[1].plot(epoch, df_plot['AE_index'], color='black')
axs[1].set_ylabel('AE (nT)', fontsize=14)
axs[1].grid()
axs[1].tick_params(axis='both', labelsize=12)
axs[1].text(0.02, 0.85, '(b)', transform=axs[1].transAxes, fontsize=14, fontweight='bold')


# flow_speed
axs[2].plot(epoch, df_plot['flow_speed'], color='black')
axs[2].set_ylabel('Vp (km/s)', fontsize=14)
axs[2].grid()
axs[2].tick_params(axis='both', labelsize=12)
axs[2].text(0.02, 0.85, '(c)', transform=axs[2].transAxes, fontsize=14, fontweight='bold')


# proton_density
axs[3].plot(epoch, df_plot['proton_density'], color='black')
axs[3].set_ylabel('Np (cm⁻³)', fontsize=14)
axs[3].grid()
axs[3].tick_params(axis='both', labelsize=12)
axs[3].text(0.02, 0.85, '(d)', transform=axs[3].transAxes, fontsize=14, fontweight='bold')


# temperature
axs[4].plot(epoch, df_plot['temperature'], color='black')
axs[4].set_ylabel('Tp (K)', fontsize=14)
axs[4].grid()
axs[4].tick_params(axis='both', labelsize=12)
axs[4].text(0.02, 0.85, '(e)', transform=axs[4].transAxes, fontsize=14, fontweight='bold')
formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((3, 5))
axs[4].yaxis.set_major_formatter(formatter)


# beta_plasma
# Suavização com janela de 5 minutos
df_plot['beta_smooth'] = df_plot['beta_plasma'].rolling(
    window=5, center=True, min_periods=1
).mean()
# Plot
axs[5].plot(epoch, df_plot['beta_smooth'], color='black')
axs[5].set_yscale('log')
axs[5].set_ylabel(r'Plasma $\beta$', fontsize=14)
axs[5].set_yticks([0.1, 1, 10])
axs[5].set_yticklabels([r'$10^{-1}$', r'$10^{0}$', r'$10^{1}$'])
axs[5].grid()
axs[5].tick_params(axis='both', labelsize=12)
axs[5].text(0.02, 0.85, '(f)', transform=axs[5].transAxes, fontsize=14, fontweight='bold')


# dynamic_pressure
axs[6].plot(epoch, df_plot['dynamic_pressure'], color='black')
axs[6].set_ylabel('Pdyn (nPa)', fontsize=14)
axs[6].grid()
axs[6].tick_params(axis='both', labelsize=12)
axs[6].text(0.02, 0.85, '(g)', transform=axs[6].transAxes, fontsize=14, fontweight='bold')


# Btotal and Bz
axs[7].plot(epoch, df_plot['Btotal'], color='black', label='Btotal')
axs[7].plot(epoch, df_plot['Bz'], color='red', label='Bz')
axs[7].set_ylabel('B (nT) GSE', fontsize=14)
axs[7].grid()
axs[7].tick_params(axis='both', labelsize=12)
axs[7].legend(loc='upper right', fontsize='small')
axs[7].text(0.02, 0.85, '(h)', transform=axs[7].transAxes, fontsize=14, fontweight='bold')


# Bx and By
axs[8].plot(epoch, df_plot['Bx'], color='black', label='Bx')
axs[8].plot(epoch, df_plot['By'], color='red', label='By')
axs[8].set_ylabel('B (nT) GSE', fontsize=14)
axs[8].grid()
axs[8].tick_params(axis='both', labelsize=12)
axs[8].legend(loc='upper right', fontsize='small')
axs[8].text(0.02, 0.85, '(i)', transform=axs[8].transAxes, fontsize=14, fontweight='bold')


# PVI
axs[9].plot(epoch, df_plot['PVI'], color='black')
axs[9].set_ylabel('PVI', fontsize=14)
axs[9].grid()
axs[9].tick_params(axis='both', labelsize=12)
axs[9].text(0.02, 0.85, '(j)', transform=axs[9].transAxes, fontsize=14, fontweight='bold')


# Posição da magnetopausa Rmp
axs[10].plot(epoch, df_plot['Rmp'], color='black')
axs[10].set_ylabel('Rmp (Re)', fontsize=14)
axs[10].grid()
axs[10].tick_params(axis='both', labelsize=12)
axs[10].text(0.02, 0.85, '(k)', transform=axs[10].transAxes, fontsize=14, fontweight='bold')


# Major ticks: meia-noite
major_locator = mdates.DayLocator()  # todo dia
major_formatter = mdates.DateFormatter('%m/%d %H:%M')
# Minor ticks: 06, 12, 18
minor_locator = mdates.HourLocator(byhour=[6, 12, 18])
minor_formatter = FuncFormatter(lambda x, pos: mdates.num2date(x).strftime('%H:%M'))

axs[10].xaxis.set_major_locator(major_locator)
axs[10].xaxis.set_major_formatter(major_formatter)

axs[10].xaxis.set_minor_locator(minor_locator)
axs[10].xaxis.set_minor_formatter(minor_formatter)

# Rotacionar labels dos major ticks para melhor visualização
plt.setp(axs[10].get_xticklabels(), ha='right')

# Grid
axs[10].grid(which='major', linestyle='-', linewidth=0.8)
axs[10].grid(which='minor', linestyle='--', linewidth=0.5)

axs[10].text(0.02, 0.85, '(k)', transform=axs[10].transAxes, fontsize=14, fontweight='bold')

# Ativar grid em todos os painéis
for ax in axs:
    ax.grid(which='major', linestyle='-', linewidth=0.8)
    ax.grid(which='minor', linestyle='--', linewidth=0.5)

fig.align_ylabels(axs)
#plt.tight_layout()


# --- SALVAR FIGURA --- #
output_folder = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'OMNI_RBSP_02oct2013.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()


# %% VAN ALLEN + OMNI


fig = plt.figure(figsize=(10, 21))
gs = gridspec.GridSpec(9, 1, height_ratios=[1, 1, 1, 1, 0.8, 0.8, 0.8, 0.8, 0.8], hspace=0.10)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])
ax4 = fig.add_subplot(gs[3])
ax5 = fig.add_subplot(gs[4])
ax6 = fig.add_subplot(gs[5])
ax7 = fig.add_subplot(gs[6])
ax8 = fig.add_subplot(gs[7])
ax9 = fig.add_subplot(gs[8])
#ax10 = fig.add_subplot(gs[9])
#ax11 = fig.add_subplot(gs[10])
#ax12 = fig.add_subplot(gs[11])
#ax13 = fig.add_subplot(gs[12])
#ax14 = fig.add_subplot(gs[13])
#ax15 = fig.add_subplot(gs[14])


# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index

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

ax1.set_ylabel('$L* [R_E]$', fontsize=14)
ax1.set_ylim(2.5, 5.5)
#ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax1.set_xlim(start_time, end_time)
ax1.tick_params(axis='both', labelsize=12)
ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


# Colocar "(a)" no canto superior esquerdo
ax1.text(0.01, 0.95, '(f) $VAP A$ $2.1 MeV$', transform=ax1.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar alinhado
left, bottom, width, height = ax1.get_position().bounds
cax_vapA = fig.add_axes([left + width + 0.01, bottom, 0.02, height])
cbar_vapA = fig.colorbar(pcm_vapA, cax=cax_vapA)
cbar_vapA.set_label(r'$\log_{10}$([cm$^{-2}$ (s·sr·MeV)$^{-1}$])', fontsize=12)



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

# Suavização gaussiana no domínio log com interpolação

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
ax2.set_ylabel(r'[cm$^{-2}$ (s·sr·MeV)$^{-1}$]', fontsize=14)

# Colocar "(b)" no canto superior esquerdo
ax2.text(0.01, 0.95, '(g) $VAP A$ $L* = 5 R_E$', transform=ax2.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

'''''
# Legenda alinhada
left, bottom, width, height = ax2.get_position().bounds
leg_ax_vapA = fig.add_axes([left + width + 0.01, bottom, 0.05, height])
leg_ax_vapA.set_axis_off()
for label, col in colors.items():
    leg_ax_vapA.plot([], [], '.-', color=col, label=label)
leg_vapA = leg_ax_vapA.legend(loc='center', frameon=False)
'''

# Legenda dentro do painel (canto inferior direito)
handles = []
for label, col in colors.items():
    h, = ax2.plot([], [], '.-', color=col, label=label)
    handles.append(h)

leg_vapA = ax2.legend(
    handles=handles,
    loc='lower right',
    frameon=False
)


# Formatação do eixo X
#ax2.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax2.set_xlim(start_time, end_time)
ax2.tick_params(axis='both', labelsize=12)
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

ax3.set_ylabel('$L* [R_E]$', fontsize=14)
ax3.set_ylim(2.5, 5.5)
#ax3.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax3.set_xlim(start_time, end_time)
ax3.tick_params(axis='both', labelsize=12)
ax3.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False) 

# Colocar "(c)" no canto superior esquerdo
ax3.text(0.01, 0.95, '(h) $VAP B$ $2.1 MeV$', transform=ax3.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')


# Colorbar alinhado
left, bottom, width, height = ax3.get_position().bounds
cax_vapB = fig.add_axes([left + width + 0.01, bottom, 0.02, height])
cbar_vapB = fig.colorbar(pcm_vapB, cax=cax_vapB)
cbar_vapB.set_label(r'$\log_{10}$([cm$^{-2}$ (s·sr·MeV)$^{-1}$])', fontsize=12)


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

# Suavização gaussiana no domínio log com interpolação 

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

ax4.set_ylabel(r'[cm$^{-2}$ (s·sr·MeV)$^{-1}$]', fontsize=14)
ax4.set_xlim(start_time, end_time)
ax4.tick_params(axis='both', labelsize=12)
ax4.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


# Colocar "(b)" no canto superior esquerdo
ax4.text(0.01, 0.95, '(i) $VAP B$ $L* = 5 R_E$', transform=ax4.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

'''''
# Legenda alinhada
left, bottom, width, height = ax4.get_position().bounds
leg_ax_vapB = fig.add_axes([left + width + 0.01, bottom, 0.05, height])
leg_ax_vapB.set_axis_off()
for label, col in colors.items():
    leg_ax_vapB.plot([], [], '.-', color=col, label=label)
leg_vapB = leg_ax_vapB.legend(loc='center', frameon=False)
'''''

# Legenda dentro do painel (canto inferior direito)
handles = []
for label, col in colors.items():
    h, = ax4.plot([], [], '.-', color=col, label=label)
    handles.append(h)

leg_vapB = ax4.legend(
    handles=handles,
    loc='lower right',
    frameon=False
)


# ---------------- Painéis OMNI ----------------

# SYMH_index
ax5.plot(epoch, df_plot['SYMH_index'], color='black')
ax5.set_ylabel('SYMH (nT)', fontsize=14)
ax5.text(0.02, 0.85, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold')
ax5.tick_params(axis='both', labelsize=12, bottom=False, top=False, labelbottom=False)


# AE_index
#ax6.plot(epoch, df_plot['AE_index'], color='black')
#ax6.set_ylabel('AE (nT)', fontsize=14)
#ax6.tick_params(axis='both', labelsize=12)
#ax6.text(0.02, 0.85, '(b)', transform=ax6.transAxes, fontsize=14, fontweight='bold')


# flow_speed
#ax6.plot(epoch, df_plot['flow_speed'], color='black')
#ax6.set_ylabel('Vp (km/s)', fontsize=14)
#ax6.tick_params(axis='both', labelsize=12)
#ax6.text(0.02, 0.85, '(c)', transform=ax6.transAxes, fontsize=14, fontweight='bold')


# proton_density
#ax7.plot(epoch, df_plot['proton_density'], color='black')
#ax7.set_ylabel('Np (cm⁻³)', fontsize=14)
#ax7.tick_params(axis='both', labelsize=12)
#ax7.text(0.02, 0.85, '(d)', transform=ax7.transAxes, fontsize=14, fontweight='bold')

# temperature
#ax9.plot(epoch, df_plot['temperature'], color='black')
#ax9.set_ylabel('Tp (K)', fontsize=14)
#ax9.tick_params(axis='both', labelsize=12)
#ax9.text(0.02, 0.85, '(e)', transform=ax9.transAxes, fontsize=14, fontweight='bold')
#formatter = ScalarFormatter(useMathText=True)
#formatter.set_scientific(True)
#formatter.set_powerlimits((3, 5))
#ax9.yaxis.set_major_formatter(formatter)


# beta_plasma
# Suavização com janela de 5 minutos
#df_plot['beta_smooth'] = df_plot['beta_plasma'].rolling(
#    window=5, center=True, min_periods=1
#).mean()
# Plot
#ax8.plot(epoch, df_plot['beta_smooth'], color='black')
#ax8.set_yscale('log')
#ax8.set_ylabel(r'Plasma $\beta$', fontsize=14)
#ax8.set_yticks([0.1, 1, 10])
#ax8.set_yticklabels([r'$10^{-1}$', r'$10^{0}$', r'$10^{1}$'])
#ax8.tick_params(axis='both', labelsize=12)
#ax8.text(0.02, 0.85, '(f)', transform=ax8.transAxes, fontsize=14, fontweight='bold')


# dynamic_pressure
ax6.plot(epoch, df_plot['dynamic_pressure'], color='black')
ax6.set_ylabel('Pdyn (nPa)', fontsize=14)
ax6.tick_params(axis='both', labelsize=12)
ax6.text(0.02, 0.85, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold')

# Btotal and Bz
ax7.plot(epoch, df_plot['Btotal'], color='black', label='Btotal')
ax7.plot(epoch, df_plot['Bz'], color='red', label='Bz')
ax7.set_ylabel('B (nT) GSE', fontsize=14)
ax7.tick_params(axis='both', labelsize=12)
ax7.legend(loc='upper right', fontsize='small')
ax7.text(0.02, 0.85, '(g)', transform=ax7.transAxes, fontsize=14, fontweight='bold')

# Bx and By
#ax8.plot(epoch, df_plot['Bx'], color='black', label='Bx')
#ax8.plot(epoch, df_plot['By'], color='red', label='By')
#ax8.set_ylabel('B (nT) GSE', fontsize=14)
#ax8.tick_params(axis='both', labelsize=12)
#ax8.legend(loc='upper right', fontsize='small')
#ax8.text(0.02, 0.85, '(h)', transform=ax8.transAxes, fontsize=14, fontweight='bold')


# PVI
ax8.plot(epoch, df_plot['PVI'], color='black')
ax8.set_ylabel('PVI', fontsize=14)
ax8.tick_params(axis='both', labelsize=12)
ax8.text(0.02, 0.85, '(h)', transform=ax8.transAxes, fontsize=14, fontweight='bold')

# Posição da magnetopausa Rmp
ax9.plot(epoch, df_plot['Rmp'], color='black')
ax9.set_ylabel('Rmp (Re)', fontsize=14)
ax9.tick_params(axis='both', labelsize=12)
ax9.text(0.02, 0.85, '(i)', transform=ax9.transAxes, fontsize=14, fontweight='bold')

data_axes = [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9]

# Ativar grid em todos os painéis, exceto a) e c)
for i, ax in enumerate(data_axes):
    if i not in [0, 2]:  # a) e c)
        ax.grid(which='major', linestyle='-', linewidth=0.8)
        ax.grid(which='minor', linestyle='--', linewidth=0.5)


# Ocultar labels do eixo x em todos exceto o último
for ax in data_axes[:-1]:
    ax.set_xlim(start_time, end_time)
    ax.tick_params(axis='x', bottom=False, labelbottom=False)

# Configurar apenas no último painel
ax9.set_xlim(start_time, end_time)
ax9.tick_params(axis='x', bottom=True, labelbottom=True)
plt.setp(ax9.get_xticklabels(), ha='right', rotation=30)

# Alinhar ylabels
fig.align_ylabels(fig.get_axes())


# --- SALVAR FIGURA --- #
output_folder = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'OMNI_RBSP_teste_02oct2013.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
# %%







#%%----------------- NEW VERSION - OMNI FIRST, VAN ALLEN SECOND -----------------

fig = plt.figure(figsize=(10, 20))

gs = gridspec.GridSpec(
    nrows=9,
    ncols=2,
    figure=fig,
    width_ratios=[18, 1],      # colorbar and labels column
    height_ratios=[0.8, 0.8, 0.8, 0.8, 0.8, 1, 1, 1, 1],  # rows for each panel
    hspace=0.15,
    wspace=0.05
)

# Axis definitions
ax_0 = fig.add_subplot(gs[0, 0])
ax_1 = fig.add_subplot(gs[1, 0], sharex=ax_0)
ax_2 = fig.add_subplot(gs[2, 0], sharex=ax_0)
ax_3 = fig.add_subplot(gs[3, 0], sharex=ax_0)
ax_4 = fig.add_subplot(gs[4, 0], sharex=ax_0)
ax_5 = fig.add_subplot(gs[5, 0], sharex=ax_0)
ax_6 = fig.add_subplot(gs[6, 0], sharex=ax_0)
ax_7 = fig.add_subplot(gs[7, 0], sharex=ax_0)
ax_8 = fig.add_subplot(gs[8, 0], sharex=ax_0)

# Axis dedicated to legends and colorbar
leg_c = fig.add_subplot(gs[2, 1]) #magnetic field components

cax_vapA = fig.add_subplot(gs[5, 1])  # colorbar vap A 
leg_vapA = fig.add_subplot(gs[6, 1])  # legend vap A

cax_vapB = fig.add_subplot(gs[7, 1])  # colorbar vap B 
leg_vapB = fig.add_subplot(gs[8, 1])  # legend vap B

# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index


#-------------- Painéis OMNI ----------------
# SYMH_index
ax_0.plot(epoch, df_plot['SYMH_index'], color='black')
ax_0.set_ylabel('SYMH (nT)', fontsize=14)
ax_0.text(0.02, 0.85, '(a)', transform=ax_0.transAxes, fontsize=14, fontweight='bold')
ax_0.tick_params(axis='both', labelsize=12, bottom=False, top=False, labelbottom=False)

# dynamic_pressure
ax_1.plot(epoch, df_plot['dynamic_pressure'], color='black')
ax_1.set_ylabel('Pdyn (nPa)', fontsize=14)
ax_1.tick_params(axis='both', labelsize=12)
ax_1.text(0.02, 0.85, '(b)', transform=ax_1.transAxes, fontsize=14, fontweight='bold')

# Btotal and Bz
ax_2.plot(epoch, df_plot['Btotal'], color='black', label='Btotal')
ax_2.plot(epoch, df_plot['Bz'], color='red', label='Bz')
ax_2.set_ylabel('B (nT) GSE', fontsize=14)
ax_2.tick_params(axis='both', labelsize=12)
leg_c.axis('off')
handles, labels = ax_2.get_legend_handles_labels()
leg_c.legend(
    handles,
    labels,
    loc='center left',
    fontsize=12,
    frameon=False
)
ax_2.text(0.02, 0.85, '(c)', transform=ax_2.transAxes, fontsize=14, fontweight='bold')

# PVI
ax_3.plot(epoch, df_plot['PVI'], color='black')
ax_3.set_ylabel('PVI', fontsize=14)
ax_3.tick_params(axis='both', labelsize=12)
ax_3.text(0.02, 0.85, '(d)', transform=ax_3.transAxes, fontsize=14, fontweight='bold')

# Posição da magnetopausa Rmp
ax_4.plot(epoch, df_plot['Rmp'], color='black')
ax_4.set_ylabel('Rmp (Re)', fontsize=14)
ax_4.tick_params(axis='both', labelsize=12)
ax_4.text(0.02, 0.85, '(e)', transform=ax_4.transAxes, fontsize=14, fontweight='bold')


# ---------------- VAP-A ----------------
# ---------------- Painel f: Fluxo Omnidirecional ----------------
T_grid_dt_vapA = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapA])
pcm_vapA = ax_5.pcolormesh(
    T_grid_dt_vapA,
    L_grid_vapA,
    np.log10(np.where(flux_interp_vapA > 0, flux_interp_vapA, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax_5.set_ylabel('$L* [R_E]$', fontsize=14)
ax_5.set_ylim(2.5, 5.5)
#ax1.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax_5.set_xlim(start_time, end_time)
ax_5.tick_params(axis='both', labelsize=12)
ax_5.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


# Colocar "(f)" no canto superior esquerdo
ax_5.text(0.01, 0.95, '(f) $VAP A$ $2.1 MeV$', transform=ax_5.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')

# Colorbar alinhado
cbar_vapA = fig.colorbar(
    pcm_vapA,
    cax=cax_vapA
)


cbar_vapA.set_label(
    r'$\log_{10}$([cm$^{-2}$ (s·sr·MeV)$^{-1}$])',
    fontsize=12
)
cbar_vapA.ax.tick_params(labelsize=11)



# ---------------- VAP-A ----------------
# ---------------- Painel g: Fluxo para L* fixo ----------------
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

# Suavização gaussiana no domínio log com interpolação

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
    ax_6.plot(time_L5_vapA, f, marker='o', linestyle='-', label=label, color=colors[label])

ax_6.set_yscale('log')
ax_6.set_ylabel(r'[cm$^{-2}$ (s·sr·MeV)$^{-1}$]', fontsize=14)

# Colocar "(g)" no canto superior esquerdo
ax_6.text(0.01, 0.95, '(g) $VAP A$ $L* = 5 R_E$', transform=ax_6.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')


leg_vapA.axis('off')
handles, labels = ax_6.get_legend_handles_labels()
leg_vapA.legend(
    handles,
    labels,
    loc='center left',
    frameon=False,
    fontsize=12
)


# Formatação do eixo X
#ax2.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax_6.set_xlim(start_time, end_time)
ax_6.tick_params(axis='both', labelsize=12)
ax_6.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

##TICKS NO EIXO Y:
from matplotlib.ticker import LogLocator, NullLocator

# Escala log
ax_6.set_yscale('log')

# Major ticks em 10^0, 10^1, 10^2, ...
ax_6.yaxis.set_major_locator(LogLocator(base=10.0))

# Remove minor ticks
ax_6.yaxis.set_minor_locator(NullLocator())

# Grid apenas nas major ticks
ax_6.grid(which='major', axis='y', linestyle='-', linewidth=0.5)
ax_6.grid(which='minor', axis='y', visible=False)
##



# ---------------- VAP-B ----------------
# ---------------- Painel H: Fluxo Omnidirecional ----------------
T_grid_dt_vapB = np.array([dt.datetime.utcfromtimestamp(t * 86400) for t in time_grid_vapB])
pcm_vapB = ax_7.pcolormesh(
    T_grid_dt_vapB,
    L_grid_vapB,
    np.log10(np.where(flux_interp_vapB > 0, flux_interp_vapB, np.nan)),
    shading='gouraud',
    cmap='viridis',
    vmin=-1,
    vmax=5
)

ax_7.set_ylabel('$L* [R_E]$', fontsize=14)
ax_7.set_ylim(2.5, 5.5)
#ax3.set_xlim(dt.datetime(2013, 10, 1, 12, 0), dt.datetime(2013, 10, 3, 12, 0))
ax_7.set_xlim(start_time, end_time)
ax_7.tick_params(axis='both', labelsize=12)
ax_7.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False) 
# Colocar "(h)" no canto superior esquerdo
ax_7.text(0.01, 0.95, '(h) $VAP B$ $2.1 MeV$', transform=ax_7.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')


# Colorbar alinhado
cbar_vapB = fig.colorbar(
    pcm_vapB,
    cax=cax_vapB
)

cbar_vapB.set_label(
    r'$\log_{10}$([cm$^{-2}$ (s·sr·MeV)$^{-1}$])',
    fontsize=12
)
cbar_vapB.ax.tick_params(labelsize=11)



# ---------------- VAP-B ----------------
# ---------------- Painel I: Fluxo para L* fixo ----------------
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

# Suavização gaussiana no domínio log com interpolação 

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
    ax_8.plot(time_L5_vapB, f, marker='o', linestyle='-', label=label, color=colors[label])

ax_8.set_yscale('log')

ax_8.set_ylabel(r'[cm$^{-2}$ (s·sr·MeV)$^{-1}$]', fontsize=14)
ax_8.set_xlim(start_time, end_time)
ax_8.tick_params(axis='both', labelsize=12)
ax_8.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


##TICKS NO EIXO Y:
from matplotlib.ticker import LogLocator, NullLocator

# Escala log
ax_8.set_yscale('log')

# Major ticks em 10^0, 10^1, 10^2, ...
ax_8.yaxis.set_major_locator(LogLocator(base=10.0))

# Remove minor ticks
ax_8.yaxis.set_minor_locator(NullLocator())

# Grid apenas nas major ticks
ax_8.grid(which='major', axis='y', linestyle='-', linewidth=0.5)
ax_8.grid(which='minor', axis='y', visible=False)
##

# Colocar "(b)" no canto superior esquerdo
ax_8.text(0.01, 0.95, '(i) $VAP B$ $L* = 5 R_E$', transform=ax_8.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='left', color='k')



leg_vapB.axis('off')
handles, labels = ax_8.get_legend_handles_labels()
leg_vapB.legend(
    handles,
    labels,
    loc='center left',
    frameon=False,
    fontsize=12
)




# ------------------------------------------------------------------
# CONFIGURAÇÃO DAS TICKS
# ------------------------------------------------------------------
data_axes = [ax_0, ax_1, ax_2, ax_3, ax_4, ax_5, ax_6, ax_7, ax_8]

# Major ticks a cada 6 horas
major_locator = mdates.DayLocator()
major_formatter = mdates.DateFormatter('%m/%d\n%H:%M')

# Minor ticks a cada 1 hora
minor_locator = mdates.HourLocator(byhour=[6, 12, 18])
minor_formatter = mdates.DateFormatter('%H:%M')

# ------------------------------------------------------------------
# APLICAR CONFIGURAÇÃO EM TODOS OS PAINÉIS
# ------------------------------------------------------------------

for i, ax in enumerate(data_axes):

    ax.set_xlim(start_time, end_time)

    # Mesmos locators para todos os eixos
    ax.xaxis.set_major_locator(major_locator)
    ax.xaxis.set_minor_locator(minor_locator)
    ax.grid(which='major', linestyle='-', linewidth=0.5)
    ax.grid(which='minor', linestyle='--', linewidth=0.3)

# ------------------------------------------------------------------
# ESCONDER LABELS DOS PAINÉIS SUPERIORES
# ------------------------------------------------------------------

for ax in data_axes[:-1]:
    ax.tick_params(which='both', axis='x', labelbottom=False)

# ------------------------------------------------------------------
# CONFIGURAR ÚLTIMO PAINEL
# ------------------------------------------------------------------

ax_8.xaxis.set_major_formatter(major_formatter)
ax_8.xaxis.set_minor_formatter(minor_formatter)
ax_8.tick_params(which='both', axis='x', labelbottom=True)



# Alinhar ylabels
fig.align_ylabels(fig.get_axes())


# --- SALVAR FIGURA --- #
output_folder = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'RBSP_OMNI_FINAL_02oct2013.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()



















































#%% ---------------------------- GRÁFICOS OMNI ZOOM --------------

fig = plt.figure(figsize=(10, 10))
gs = gridspec.GridSpec(5, 1, height_ratios=[1, 1, 1, 1, 1], hspace=0.10)

# Criar os eixos
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])
ax4 = fig.add_subplot(gs[3])
ax5 = fig.add_subplot(gs[4])

start_time = datetime(2013, 10, 2, 1, 0)
end_time = datetime(2013, 10, 2, 9, 0)

# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index


# ---------------- Painéis OMNI ----------------

# SYMH_index
ax1.plot(epoch, df_plot['SYMH_index'], color='black')
ax1.set_ylabel('SYMH (nT)', fontsize=14)
ax1.text(0.02, 0.85, '(j)', transform=ax1.transAxes, fontsize=14, fontweight='bold')
ax1.tick_params(axis='both', labelsize=12, bottom=False, top=False, labelbottom=False)

# dynamic_pressure
ax2.plot(epoch, df_plot['dynamic_pressure'], color='black')
ax2.set_ylabel('Pdyn (nPa)', fontsize=14)
ax2.tick_params(axis='both', labelsize=12)
ax2.text(0.02, 0.85, '(k)', transform=ax2.transAxes, fontsize=14, fontweight='bold')

# Btotal and Bz
ax3.plot(epoch, df_plot['Btotal'], color='black', label='Btotal')
ax3.plot(epoch, df_plot['Bz'], color='red', label='Bz')
ax3.set_ylabel('B (nT) GSE', fontsize=14)
ax3.tick_params(axis='both', labelsize=14)
ax3.legend(loc='upper right', fontsize='small')
ax3.text(0.02, 0.85, '(l)', transform=ax3.transAxes, fontsize=14, fontweight='bold')


# PVI
ax4.plot(epoch, df_plot['PVI'], color='black')
ax4.set_ylabel('PVI', fontsize=14)
ax4.tick_params(axis='both', labelsize=12)
ax4.text(0.02, 0.85, '(m)', transform=ax4.transAxes, fontsize=14, fontweight='bold')

# Posição da magnetopausa Rmp
ax5.plot(epoch, df_plot['Rmp'], color='black')
ax5.set_ylabel('Rmp (Re)', fontsize=14)
ax5.tick_params(axis='both', labelsize=12)
ax5.text(0.02, 0.15, '(n)', transform=ax5.transAxes, fontsize=14, fontweight='bold')



# ------------------------------------------------------------------
# CONFIGURAÇÃO DAS TICKS
# ------------------------------------------------------------------
data_axes = [ax1, ax2, ax3, ax4, ax5]

# Major ticks a cada 2 horas
major_locator = mdates.HourLocator(interval=2)
major_formatter = mdates.DateFormatter('%H:%M')

# Minor ticks a cada 1 hora
minor_locator = mdates.HourLocator(interval=1)

# APLICAR CONFIGURAÇÃO EM TODOS OS PAINÉIS
for ax in data_axes:

    ax.set_xlim(start_time, end_time)

    # ticks
    ax.xaxis.set_major_locator(major_locator)
    ax.xaxis.set_minor_locator(minor_locator)

    # grid alinhado às ticks
    ax.grid(which='major',
            axis='x',
            linestyle='-',
            linewidth=0.6)

    ax.grid(which='minor',
            axis='x',
            linestyle='--',
            linewidth=0.4)
    ax.grid(which='major', axis='y', linestyle='-', linewidth=0.5)

# ESCONDER LABELS DOS PAINÉIS SUPERIORES
for ax in data_axes[:-1]:

    ax.tick_params(axis='x',
                   which='both',
                   bottom=False,
                   labelbottom=False)

# CONFIGURAR ÚLTIMO PAINEL
ax5.xaxis.set_major_formatter(major_formatter)
# Mostrar apenas labels das major ticks
ax5.tick_params(axis='x',
                which='major',
                bottom=True,
                labelbottom=True,
                labelsize=12)

# Minor ticks sem labels
ax5.tick_params(axis='x',
                which='minor',
                bottom=True,
                labelbottom=False)

# Alinhar ylabels
fig.align_ylabels(fig.get_axes())


# --- SALVAR FIGURA --- #
output_folder = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'OMNI_firstphase_02oct2013.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
# %%

