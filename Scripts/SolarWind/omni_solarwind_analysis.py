"""
Reading and processing OMNI Web CDF data, manually downloaded from
https://cdaweb.gsfc.nasa.gov/. Default event: ICME of 2014-12-21.
Includes solar wind parameters, magnetic field components, geomagnetic indices, and alpha ratio (NaNp_Ratio).

PySPEDAS was not used because the alpha-ratio variable is not available when downloading data through it.

Author: Karen Ferreira  
August 2025
"""
#%%

import os
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import ScalarFormatter

from solarwind_tools.config import DATA_DIR, FIGURES_DIR
from solarwind_tools.omni import read_omni

#%%
# 1 INTERVALO DE TEMPO
start_time = datetime(2014, 12, 21, 0, 0)
end_time = datetime(2014, 12, 23, 0, 0)


# 2 CAMINHO E ARQUIVO OMNI
# Arquivo mensal com os dados de dezembro de 2014
arquivo_omni = DATA_DIR / 'OMNI' / 'omni_hro2_1min_20141201_v01.cdf'


# 3 LER OS DADOS (valores de preenchimento viram NaN)
df_omni = read_omni(arquivo_omni)

#%%
# 4 CRIAR OS GRÁFICOS

# Filtrar df_omni pelo intervalo de tempo desejado
df_plot = df_omni[(df_omni.index >= start_time) & (df_omni.index <= end_time)]

epoch = df_plot.index

fig, axs = plt.subplots(9, 1, figsize=(10, 16), sharex=True)
fig.subplots_adjust(hspace=0.25)

# SYMH_index
axs[0].plot(epoch, df_plot['SYMH_index'], color='black')
axs[0].set_ylabel('SYMH (nT)', fontsize=14)
axs[0].grid()
axs[0].tick_params(axis='both', labelsize=14)
axs[0].text(0.02, 0.85, '(a)', transform=axs[0].transAxes, fontsize=14, fontweight='bold')

# AE_index
axs[1].plot(epoch, df_plot['AE_index'], color='black')
axs[1].set_ylabel('AE (nT)', fontsize=14)
axs[1].grid()
axs[1].tick_params(axis='both', labelsize=14)
axs[1].text(0.02, 0.85, '(b)', transform=axs[1].transAxes, fontsize=14, fontweight='bold')

# flow_speed
axs[2].plot(epoch, df_plot['flow_speed'], color='black')
axs[2].set_ylabel('Vp (km/s)', fontsize=14)
axs[2].grid()
axs[2].tick_params(axis='both', labelsize=14)
axs[2].text(0.02, 0.85, '(c)', transform=axs[2].transAxes, fontsize=14, fontweight='bold')

# proton_density
axs[3].plot(epoch, df_plot['proton_density'], color='black')
axs[3].set_ylabel('Np (cm⁻³)', fontsize=14)
axs[3].grid()
axs[3].tick_params(axis='both', labelsize=14)
axs[3].text(0.02, 0.85, '(d)', transform=axs[3].transAxes, fontsize=14, fontweight='bold')

# temperature
axs[4].plot(epoch, df_plot['temperature'], color='black')
axs[4].set_ylabel('Tp (K)', fontsize=14)
axs[4].grid()
axs[4].tick_params(axis='both', labelsize=14)
axs[4].text(0.02, 0.85, '(e)', transform=axs[4].transAxes, fontsize=14, fontweight='bold')

formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((3, 5))
axs[4].yaxis.set_major_formatter(formatter)

# Btotal
axs[5].plot(epoch, df_plot['Btotal'], color='black', label='|B|')
axs[5].plot(epoch, df_plot['Bz'], color='red', label='Bz')
axs[5].set_ylabel('B (nT) GSE', fontsize=14)
axs[5].grid()
axs[5].tick_params(axis='both', labelsize=14)
axs[5].legend(loc='upper right', fontsize='small')
axs[5].text(0.02, 0.85, '(f)', transform=axs[5].transAxes, fontsize=14, fontweight='bold')

# Bz
#axs[6].plot(epoch, df_plot['Bz'], color='black')
#axs[6].set_ylabel('Bz (nT) GSE', fontsize=14)
#axs[6].grid()
#axs[6].tick_params(axis='both', labelsize=12)
#axs[6].text(0.02, 0.85, '(g)', transform=axs[6].transAxes, fontsize=14, fontweight='bold')

# Bx and By
axs[6].plot(epoch, df_plot['Bx'], color='black', label='Bx')
axs[6].plot(epoch, df_plot['By'], color='red', label='By')
axs[6].set_ylabel('B (nT) GSE', fontsize=14)
axs[6].grid()
axs[6].tick_params(axis='both', labelsize=14)
axs[6].legend(loc='upper right', fontsize='small')
axs[6].text(0.02, 0.85, '(g)', transform=axs[6].transAxes, fontsize=14, fontweight='bold')

# beta_plasma
axs[7].plot(epoch, df_plot['beta_plasma'], color='black')
axs[7].set_yscale('log')
axs[7].set_ylabel(r'$\beta$', fontsize=14)
axs[7].grid()
axs[7].tick_params(axis='both', labelsize=14)
axs[7].text(0.02, 0.85, '(h)', transform=axs[7].transAxes, fontsize=14, fontweight='bold')

# alpha_ratio
axs[8].plot(epoch, df_plot['alpha_ratio'], color='black')
axs[8].set_ylabel(r'$\alpha$ Ratio', fontsize=14)
axs[8].grid()
axs[8].tick_params(axis='both', labelsize=14)
axs[8].set_xlabel('Time (UT)', fontsize=14)

#Configura as ticks no eixo x
axs[8].xaxis.set_major_locator(mdates.DayLocator())           # marcações maiores à meia-noite
axs[8].xaxis.set_major_formatter(mdates.DateFormatter('\n%Y-%m-%d'))  # data abaixo das horas
axs[8].xaxis.set_minor_locator(mdates.HourLocator(byhour=[3, 6, 9, 12, 15, 18, 21]))
axs[8].xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))
axs[8].text(0.02, 0.85, '(i)', transform=axs[8].transAxes, fontsize=14, fontweight='bold')

plt.setp(axs[8].get_xticklabels(), ha='center', fontsize=14)
fig.align_ylabels(axs)
plt.tight_layout()

#confirura o grid
for ax in axs:
    ax.grid(which='both', linestyle='--', linewidth=0.5)

output_folder = FIGURES_DIR
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, 'OMNI_ICME_20141221.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.show()
# %%
