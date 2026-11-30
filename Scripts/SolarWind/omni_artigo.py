"""
*VERSÃO UTILIZADA NO ARTIGO*

Análise e plot de dados OMNI Web (CDF)
https://cdaweb.gsfc.nasa.gov/
hro2 1 min 
Quando seleciona vários dias o arquivo já combiana os dias em um único CDF.
Este script realiza:

1. Leitura de dados OMNI Web (CDF) contendo:
   - Índices geomagnéticos: SYMH, AE
   - Parâmetros do vento solar: Vp, Np, Tp, Pdyn
   - Campo magnético: Bx, By, Bz, Btotal
   - Beta do plasma (β)

2. Tratamento dos dados:
   - Substituição de valores inválidos
   - Interpolação polinomial para pequenos gaps
   - Remoção de NaNs remanescentes

3. Cálculos adicionais:
   - PVI (Partial Variance of Increments) a partir de Btotal
   - Posição da magnetopausa (Rmp) pelo modelo de Shue et al., 1998

4. Criação de gráficos:
   - 11 painéis empilhados com os parâmetros tratados e calculados
   - Escala logarítmica para β com suavização
   - Grid, ticks e formatação customizados para todos os painéis

5. Salvamento da figura final em pasta especificada.

Autor: Karen Ferreira  
Data: Novembro de 2025
"""

# %% ---------------------------- IMPORTS ----------------------------

import os
import re
import cdflib
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import matplotlib.ticker as mticker
import matplotlib.dates as mdates


# %% ---------------------------- 1. INTERVALO DE TEMPO --------------
start_time = datetime(2015, 6, 21, 0, 0)
end_time = datetime(2015, 6, 30, 0, 0)


# %% ---------------------------- 2. CAMINHO OMNI -------------------------
caminho_omni = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\OMNI'



# %% ---------------------------- 3. FUNÇÃO PARA LISTAR ARQUIVOS OMNI ----------
def listar_arquivos_omni(caminho, start_time, end_time):
    arquivos = sorted([f for f in os.listdir(caminho) if f.endswith('.cdf')])

    def extrair_data(nome_arquivo):
        m = re.search(r'(\d{8})', nome_arquivo)
        if m:
            return datetime.strptime(m.group(1), '%Y%m%d')
        return None

    arquivos_filtrados = []
    for f in arquivos:
        data_f = extrair_data(f)
        if data_f and start_time.date() <= data_f.date() <= end_time.date():
            arquivos_filtrados.append(os.path.join(caminho, f))

    return arquivos_filtrados


arquivos_omni = listar_arquivos_omni(caminho_omni, start_time, end_time)

print(f"OMNI: {len(arquivos_omni)} arquivos")
for f in arquivos_omni:
    print(os.path.basename(f))


# %% ---------------------------- 4. ABRIR ARQUIVO OMNI --------------
if len(arquivos_omni) == 0:
    raise FileNotFoundError("Nenhum arquivo OMNI encontrado no intervalo especificado.")

caminho_arquivo_omni = arquivos_omni[0]
cdf_omni = cdflib.CDF(caminho_arquivo_omni)

# Exibir variáveis
print(cdf_omni.cdf_info().rVariables)
print(cdf_omni.cdf_info().zVariables)


# %% ---------------------------- 4. EXTRACAO VARIÁVEIS OMNI --------------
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


# %% ---------------------------- 5. TRATAMENTO DOS DADOS --------------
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


# %% ---------------------------- 6. TRANSFORMAR DADOS TRATADOS EM DATAFRAME OMNI --------------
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


# %% ---------------------------- 7. INTERPOLAÇÃO DOS DADOS FALTANTES --------------
# Interpolação polinomial de 3ª ordem
# Limit=5 garante que apenas pequenos gaps (até 5 min) sejam preenchidos
df_omni = df_omni.interpolate(method='polynomial', order=3, limit=5)
# Remover possíveis NaNs restantes nas bordas (ou gaps muito grandes)
df_omni = df_omni.dropna(how='any')


# %% ---------------------------- 8. CÁLCULO DO PVI (Partial Variance of Increments) --------------
tau = 1  # intervalo temporal em minutos (ajustável)
# Calcular os incrementos δB = Btotal(t+τ) - Btotal(t)
df_omni['delta_B'] = df_omni['Btotal'].shift(-tau) - df_omni['Btotal']
# Calcular ⟨|δB|²⟩ — média global do quadrado dos incrementos
mean_deltaB2 = np.nanmean(df_omni['delta_B']**2)
# Calcular o PVI normalizado
df_omni['PVI'] = np.abs(df_omni['delta_B']) / np.sqrt(mean_deltaB2)



# %% ---------------------------- 9. CÁLCULO DA POSIÇÃO DA MAGNETOPAUSA (Shue et al., 1998) --------------
# Equação de Shue 1998: Rmp = (10.22 + 1.29 * tanh(0.184 * (Bz + 8.14))) * Pdyn^(-1/6.6)
df_omni['Rmp'] = (10.22 + 1.29 * np.tanh(0.184 * (df_omni['Bz'] + 8.14))) * (df_omni['dynamic_pressure'] ** (-1/6.6))



# %% ---------------------------- 10. CRIAR OS GRÁFICOS --------------

# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index

fig, axs = plt.subplots(11, 1, figsize=(12, 18), sharex=True)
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

output_file = os.path.join(output_folder, 'OMNI_june2015.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
# %%
