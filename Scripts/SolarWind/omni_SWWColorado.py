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
Data: Março de 2025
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

start_time = datetime(2025, 12, 19, 0, 0)
end_time = datetime(2025, 12, 22, 0, 0)


# %% ---------------------------- 2. CAMINHO OMNI -------------------------

caminho_omni = r'C:\Users\karen\Programas\solarwind-analysis-tools\Data\OMNI'

print("Arquivos encontrados na pasta:")
for f in os.listdir(caminho_omni):
    print(f)


# %% ---------------------------- 3. FUNÇÃO PARA LISTAR ARQUIVOS OMNI ----------

def listar_arquivos_omni(caminho, start_time, end_time):
    """
    Lista arquivos OMNI mensais (hro2 1min) dentro do intervalo de meses desejado.
    """

    arquivos = sorted([
        f for f in os.listdir(caminho)
        if f.lower().endswith('.cdf') and 'omni_hro2_1min' in f.lower()
    ])

    arquivos_filtrados = []

    inicio = (start_time.year, start_time.month)
    fim = (end_time.year, end_time.month)

    for f in arquivos:
        # extrai YYYYMM do padrão YYYYMMDD
        m = re.search(r'(\d{4})(\d{2})\d{2}', f)
        if m:
            ano = int(m.group(1))
            mes = int(m.group(2))
            ano_mes = (ano, mes)

            if inicio <= ano_mes <= fim:
                arquivos_filtrados.append(os.path.join(caminho, f))

    return arquivos_filtrados

arquivos_omni = listar_arquivos_omni(caminho_omni, start_time, end_time)

print(f"\nOMNI: {len(arquivos_omni)} arquivos encontrados\n")
for f in arquivos_omni:
    print(os.path.basename(f))


# %% ---------------------------- 4. ABRIR E CONCATENAR ARQUIVOS OMNI --------------

if len(arquivos_omni) == 0:
    raise FileNotFoundError("Nenhum arquivo OMNI encontrado no intervalo especificado.")

dfs = []

for caminho_arquivo_omni in arquivos_omni:

    print(f"Abrindo: {os.path.basename(caminho_arquivo_omni)}")

    cdf_omni = cdflib.CDF(caminho_arquivo_omni)

    # --------- Extração das variáveis ---------
    epoch_raw = cdf_omni.varget('Epoch')
    epoch_dt = cdflib.cdfepoch.to_datetime(epoch_raw)
    epoch_np = np.array(epoch_dt, dtype='datetime64[ns]')

    df = pd.DataFrame({
        "Epoch": epoch_np,
        "SYMH": cdf_omni.varget('SYM_H'),
        "AE": cdf_omni.varget('AE_INDEX'),
        "Vp": cdf_omni.varget('flow_speed'),
        "Np": cdf_omni.varget('proton_density'),
        "Tp": cdf_omni.varget('T'),
        "Beta": cdf_omni.varget('Beta'),
        "Pdyn": cdf_omni.varget('Pressure'),
        "Bx": cdf_omni.varget('BX_GSE'),
        "By": cdf_omni.varget('BY_GSE'),
        "Bz": cdf_omni.varget('BZ_GSE'),
        "Btotal": cdf_omni.varget('F')
    })

    dfs.append(df)


# --------- Concatenar todos os meses ---------
df_omni = pd.concat(dfs, ignore_index=True)

# --------- Ordenar por tempo ---------
df_omni = df_omni.sort_values("Epoch")

# --------- Aplicar filtro temporal exato ---------
df_omni = df_omni[
    (df_omni["Epoch"] >= np.datetime64(start_time)) &
    (df_omni["Epoch"] <= np.datetime64(end_time))
]

print(f"\nTotal de pontos no intervalo final: {len(df_omni)}")


# %% ---------------------------- 5. TRATAMENTO DOS DADOS --------------

fill_values = [
    -1.00e+31,
    99999.898438,
    999.98999,
    9999999.0,
    9.999,
    9999.990234,
    99.9900
]

def clean_series(series):
    for val in fill_values:
        series = series.mask(np.isclose(series, val, atol=1e-5))
    return series


# Aplicar limpeza em todas as colunas físicas (exceto Epoch)
colunas_fisicas = [
    "SYMH", "AE", "Vp", "Np", "Tp",
    "Beta", "Pdyn", "Bx", "By", "Bz", "Btotal"
]

for col in colunas_fisicas:
    df_omni[col] = clean_series(df_omni[col])


# %% ---------------------------- 7. INTERPOLAÇÃO DOS DADOS FALTANTES --------------

# Garantir que o tempo está como índice
df_omni = df_omni.set_index("Epoch")

# Selecionar apenas colunas numéricas
colunas_numericas = df_omni.select_dtypes(include=[np.number]).columns

# Interpolação polinomial de 3ª ordem
# limit=5 → preenche apenas gaps de até 5 pontos consecutivos (5 minutos)
df_omni[colunas_numericas] = df_omni[colunas_numericas].interpolate(
    method='polynomial',
    order=3,
    limit=5
)

# Remover NaNs restantes (bordas ou gaps grandes)
df_omni = df_omni.dropna(how='any')

print(f"Pontos após interpolação: {len(df_omni)}")


# %% ---------------------------- 8. CÁLCULO DO PVI ----------------------------

tau = 1  # intervalo em minutos

# Incrementos δB = B(t+τ) - B(t)
df_omni['delta_B'] = df_omni['Btotal'].shift(-tau) - df_omni['Btotal']

# Remover último ponto inválido gerado pelo shift
df_omni = df_omni.iloc[:-tau]

# Média global de |δB|²
mean_deltaB2 = np.nanmean(df_omni['delta_B']**2)

if mean_deltaB2 == 0:
    raise ValueError("Média de delta_B² igual a zero. Verificar dados.")

# PVI normalizado
df_omni['PVI'] = np.abs(df_omni['delta_B']) / np.sqrt(mean_deltaB2)

# Opcional: remover coluna auxiliar
df_omni = df_omni.drop(columns=['delta_B'])


# %% ---------------------------- 9. POSIÇÃO DA MAGNETOPAUSA (Shue 1998) ----------------------------

# Garantir pressão dinâmica positiva
df_omni = df_omni[df_omni['Pdyn'] > 0]

# Fórmula de Shue et al. (1998)
df_omni['Rmp'] = (
    (10.22 + 1.29 * np.tanh(0.184 * (df_omni['Bz'] + 8.14)))
    * (df_omni['Pdyn'] ** (-1 / 6.6))
)


# %% ---------------------------- 10. CRIAR OS GRÁFICOS --------------

# Filtrar intervalo final (segurança extra)
df_plot = df_omni.loc[start_time:end_time].copy()

epoch = df_plot.index

fig, axs = plt.subplots(10, 1, figsize=(12, 16), sharex=True)
fig.subplots_adjust(hspace=0.01)

# ---------------- SYMH ----------------
axs[0].plot(epoch, df_plot['SYMH'], color='black')
axs[0].set_ylabel('SYMH (nT)', fontsize=14)
axs[0].text(0.02, 0.85, '(a)', transform=axs[0].transAxes, fontsize=14, fontweight='bold')

# ---------------- AE ----------------
axs[1].plot(epoch, df_plot['AE'], color='black')
axs[1].set_ylabel('AE (nT)', fontsize=14)
axs[1].text(0.02, 0.85, '(b)', transform=axs[1].transAxes, fontsize=14, fontweight='bold')

# ---------------- Vp ----------------
axs[2].plot(epoch, df_plot['Vp'], color='black')
axs[2].set_ylabel('Vp (km/s)', fontsize=14)
axs[2].text(0.02, 0.85, '(c)', transform=axs[2].transAxes, fontsize=14, fontweight='bold')

# ---------------- Np ----------------
axs[3].plot(epoch, df_plot['Np'], color='black')
axs[3].set_ylabel('Np (cm⁻³)', fontsize=14)
axs[3].text(0.02, 0.85, '(d)', transform=axs[3].transAxes, fontsize=14, fontweight='bold')

# ---------------- Tp ----------------
axs[4].plot(epoch, df_plot['Tp'], color='black')
axs[4].set_ylabel('Tp (K)', fontsize=14)
formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((3, 5))
axs[4].yaxis.set_major_formatter(formatter)
axs[4].text(0.02, 0.85, '(e)', transform=axs[4].transAxes, fontsize=14, fontweight='bold')

# ---------------- Beta ----------------
df_plot['Beta_smooth'] = df_plot['Beta'].rolling(
    window=5, center=True, min_periods=1
).mean()

axs[5].plot(epoch, df_plot['Beta_smooth'], color='black')
axs[5].set_yscale('log')
axs[5].set_ylabel(r'Plasma $\beta$', fontsize=14)
axs[5].set_yticks([0.1, 1, 10])
axs[5].text(0.02, 0.85, '(f)', transform=axs[5].transAxes, fontsize=14, fontweight='bold')

# ---------------- Pdyn ----------------
axs[6].plot(epoch, df_plot['Pdyn'], color='black')
axs[6].set_ylabel('Pdyn (nPa)', fontsize=14)
axs[6].text(0.02, 0.85, '(g)', transform=axs[6].transAxes, fontsize=14, fontweight='bold')

# ---------------- Btotal & Bz ----------------
axs[7].plot(epoch, df_plot['Btotal'], color='black', label='Btotal')
axs[7].plot(epoch, df_plot['Bz'], color='red', label='Bz')
axs[7].set_ylabel('B (nT) GSE', fontsize=14)
axs[7].legend(loc='upper right', fontsize='small')
axs[7].text(0.02, 0.85, '(h)', transform=axs[7].transAxes, fontsize=14, fontweight='bold')

# ---------------- Bx & By ----------------
axs[8].plot(epoch, df_plot['Bx'], color='black', label='Bx')
axs[8].plot(epoch, df_plot['By'], color='red', label='By')
axs[8].set_ylabel('B (nT) GSE', fontsize=14)
axs[8].legend(loc='upper right', fontsize='small')
axs[8].text(0.02, 0.85, '(i)', transform=axs[8].transAxes, fontsize=14, fontweight='bold')

# ---------------- PVI ----------------
#axs[9].plot(epoch, df_plot['PVI'], color='black')
#axs[9].set_ylabel('PVI', fontsize=14)
#axs[9].text(0.02, 0.85, '(j)', transform=axs[9].transAxes, fontsize=14, fontweight='bold')

# ---------------- Rmp ----------------
axs[9].plot(epoch, df_plot['Rmp'], color='black')
axs[9].set_ylabel('Rmp (Re)', fontsize=14)
axs[9].text(0.02, 0.85, '(j)', transform=axs[9].transAxes, fontsize=14, fontweight='bold')

# ---------------- Formatação do eixo X ----------------
major_locator = mdates.DayLocator()
major_formatter = mdates.DateFormatter('%m/%d %H:%M')
minor_locator = mdates.HourLocator(byhour=[6, 12, 18])

axs[9].xaxis.set_major_locator(major_locator)
axs[9].xaxis.set_major_formatter(major_formatter)
axs[9].xaxis.set_minor_locator(minor_locator)

plt.setp(axs[9].get_xticklabels(), ha='right')

# ---------------- Grid geral ----------------
for ax in axs:
    ax.grid(which='major', linestyle='-', linewidth=0.9)
    ax.grid(which='minor', linestyle='--', linewidth=0.5)
    ax.tick_params(axis='both', labelsize=12)

fig.align_ylabels(axs)

# ---------------- Salvar figura ----------------
output_folder = r'C:\Users\karen\Programas\solarwind-analysis-tools\Figures'
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'OMNI_dec2025.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
# %%
