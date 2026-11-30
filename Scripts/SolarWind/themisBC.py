#solar wind analysis for THEMIS data


# %% ---------------------------- IMPORTS ----------------------------

import os
import re
import datetime as dt
import cdflib
import numpy as np
import pandas as pd
import missingno as msno
from cdflib import cdfepoch
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import gaussian_filter1d
from scipy.signal import medfilt
from scipy.interpolate import griddata


# %% ---------------------------- 1. INTERVALO DE TEMPO --------------

start_time = dt.datetime(2026, 1, 18, 0, 0)
end_time   = dt.datetime(2026, 1, 21, 0, 0)

probe = "B"   # opções: "A", "B", "C", "D", "E"


# %% ---------------------------- 2. CAMINHO -------------------------

base_path = r"C:\Users\karen\Programas\particle_injection_projects\Data"

caminhos = {
    "B": {
        "FGM": os.path.join(base_path, "THE_B", "THE_B_FGM"),
        "ESA": os.path.join(base_path, "THE_B", "THE_B_ESA"),
    },

    "C": {
        "FGM": os.path.join(base_path, "THE_C", "THE_C_FGM"),
        "ESA": os.path.join(base_path, "THE_C", "THE_C_ESA"),
    }
}

caminho_FGM = caminhos[probe]["FGM"]
caminho_ESA = caminhos[probe]["ESA"]

outdir_figs = r'C:\Users\karen\Programas\particle_injection_projects\Figures'
os.makedirs(outdir_figs, exist_ok=True)


# %% ---------------------------- 3. FUNÇÃO PARA LISTAR ARQUIVOS ----------

def listar_arquivos(caminho, keyword, start_time, end_time):

    arquivos = sorted(
        f for f in os.listdir(caminho)
        if f.endswith(".cdf")
    )

    arquivos = [
        f for f in arquivos
        if keyword.lower() in f.lower()
    ]

    arquivos_ok = []

    for arquivo in arquivos:

        m = re.search(r"(\d{8})", arquivo)

        if m is None:
            continue

        data = dt.datetime.strptime(m.group(1), "%Y%m%d")

        if start_time.date() <= data.date() <= end_time.date():

            arquivos_ok.append(os.path.join(caminho, arquivo))

    return arquivos_ok


# %% ---------------------------- 4. CARREGAR ARQUIVOS ----------------------------

arquivos_FGM = listar_arquivos(
    caminho_FGM,
    f"th{probe.lower()}_l2_fgm",
    start_time,
    end_time,
)

arquivos_ESA = listar_arquivos(
    caminho_ESA,
    f"th{probe.lower()}_l2_esa",
    start_time,
    end_time,
)

print(f"FGM : {len(arquivos_FGM)} arquivos")
print(f"ESA : {len(arquivos_ESA)} arquivos")

# %% ---------------------------- ABRIR CDF ----------------------------

cdf_FGM = [cdflib.CDF(f) for f in arquivos_FGM]
cdf_ESA = [cdflib.CDF(f) for f in arquivos_ESA]


# %% ---------------------------- CONCATENAR ----------------------------

def concat_variable(cdf_list, variable):

    dados = []

    for cdf in cdf_list:
        dados.append(cdf.varget(variable))

    return np.concatenate(dados)

time_fgm = cdfepoch.to_datetime(
    concat_variable(cdf_FGM, "thb_fgs_time")
)

time_esa = cdfepoch.to_datetime(
    concat_variable(cdf_ESA, "thb_peif_time")
)

prefix = f"th{probe.lower()}"


time_fgm = cdfepoch.to_datetime(
    concat_variable(cdf_FGM, f"{prefix}_fgs_time")
)

time_esa = cdfepoch.to_datetime(
    concat_variable(cdf_ESA, f"{prefix}_peif_time")
)

B = concat_variable(
    cdf_FGM,
    f"{prefix}_fgs_gsm"
)

Bx = B[:,0]
By = B[:,1]
Bz = B[:,2]
Bt = B[:,3]
