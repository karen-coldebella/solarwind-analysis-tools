
#!/usr/bin/env python
"""
plot_omni_solar_wind.py
-----------------------
Plota dados do vento solar e índices geomagnéticos do OMNI
(baixados do CDAWeb via API HAPI).

Painéis:
  a) Bx, By, Bz (GSM)
  b) Velocidade do vento solar
  c) Pressão dinâmica
  d) Índice AE
  e) Índice SYM-H

Inclui:
  - Configuração global do tamanho das fontes.
  - Alinhamento dos labels dos eixos Y.
  - Linhas verticais indicando a chegada de ICMEs.
  - Identificação das ICMEs no topo do primeiro painel.
"""

#%%

import re
from io import StringIO

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import requests

from solarwind_tools.config import FIGURES_DIR


# =============================================================================
# CONFIGURAÇÕES (edite esta seção)
# =============================================================================

# -------------------------------------------------------------------------
# Aparência da figura
# -------------------------------------------------------------------------

# Tamanho global das fontes
FONT_SIZE = 16

# Distância dos labels do eixo Y em relação aos painéis
Y_LABEL_PAD = 10

# Alinhamento automático dos labels do eixo Y
Y_LABEL_ALIGNMENT = True

# Dimensões da figura
FIGURE_WIDTH = 11
PANEL_HEIGHT = 2.2

# Resolução da figura salva
FIGURE_DPI = 200

# -------------------------------------------------------------------------
# Resolução e versão dos dados OMNI
# -------------------------------------------------------------------------

# Resolução temporal: "1min", "5min" ou "hourly"
RESOLUTION = "1min"

# "hro"  -> HRO original
# "hro2" -> HRO2 definitivo
DATA_VERSION = "hro"

# -------------------------------------------------------------------------
# Período da análise
# -------------------------------------------------------------------------

START_DATE = "2015-06-21"
END_DATE = "2015-06-26"

# -------------------------------------------------------------------------
# Painéis
# -------------------------------------------------------------------------

# Opções: "b_gsm", "speed", "pdyn", "ae", "SYM_H"
PANELS = ["b_gsm", "speed", "pdyn", "ae", "SYM_H"]

# -------------------------------------------------------------------------
# Chegadas das ICMEs
# -------------------------------------------------------------------------

# Datas e horários em UT
# Formato: "YYYY-MM-DD HH:MM"

ICME_ARRIVALS = {
    "(i)": "2015-06-21 17:00",
    "(ii)": "2015-06-22 05:30",
    "(iii)": "2015-06-22 18:33",
    "(iv)": "2015-06-24 13:29",
}

# Aparência das linhas verticais
ICME_LINE_COLOR = "black"
ICME_LINE_STYLE = "--"
ICME_LINE_WIDTH = 1.0
ICME_LINE_ALPHA = 0.8

# Posição vertical das identificações das ICMEs
ICME_LABEL_Y = 0.98

# -------------------------------------------------------------------------
# Título geral
# -------------------------------------------------------------------------

TITLE_Y = 0.97

# -------------------------------------------------------------------------
# Saída
# -------------------------------------------------------------------------

SAVE_FIGURE = True
OUTPUT_DIR = FIGURES_DIR

FIGURE_NAME = (
    f"omni_{START_DATE}_{END_DATE}_{RESOLUTION}.png"
)

SHOW_FIGURE = True


# =============================================================================
# CONFIGURAÇÕES INTERNAS
# =============================================================================

HAPI_URL = "https://cdaweb.gsfc.nasa.gov/hapi"

DATASET_IDS = {
    ("hro", "1min"): "OMNI_HRO_1MIN",
    ("hro", "5min"): "OMNI_HRO_5MIN",
    ("hro2", "1min"): "OMNI_HRO2_1MIN",
    ("hro2", "5min"): "OMNI_HRO2_5MIN",
}

HOURLY_ID = "OMNI2_H0_MRG1HR"

VAR_PATTERNS = {
    "bx": r"^bx",
    "by": r"^by.*gsm",
    "bz": r"^bz.*gsm",
    "speed": r"^(flow_speed|v\d*)$",
    "pdyn": r"press",
    "ae": r"^ae(_index)?\d*$",
    "SYM_H": r"^SYM_H\d*$",
}

PANEL_NEEDS = {
    "b_gsm": [("bx", "main"), ("by", "main"), ("bz", "main")],
    "speed": [("speed", "main")],
    "pdyn": [("pdyn", "main")],
    "ae": [("ae", "main")],
    "SYM_H": [("SYM_H", "main")],
}


# =============================================================================
# CONFIGURAÇÃO GLOBAL DO MATPLOTLIB
# =============================================================================

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "mathtext.default": "regular",
})


# =============================================================================
# FUNÇÕES
# =============================================================================

def get_dataset_id(resolution, version):
    """Retorna o ID do dataset no CDAWeb."""

    if resolution == "hourly":
        return HOURLY_ID

    key = (version, resolution)

    if key not in DATASET_IDS:
        raise ValueError(
            f"Combinação inválida: resolução={resolution!r}, "
            f"versão={version!r}."
        )

    return DATASET_IDS[key]


def hapi_info(dataset_id):
    """Baixa os metadados do dataset."""

    r = requests.get(
        f"{HAPI_URL}/info",
        params={"id": dataset_id},
        timeout=60,
    )

    r.raise_for_status()

    return r.json()


def find_variable(info, quantity):
    """Procura o nome real da variável no dataset."""

    pattern = re.compile(
        VAR_PATTERNS[quantity],
        re.IGNORECASE,
    )

    names = [
        p["name"]
        for p in info["parameters"][1:]
    ]

    for name in names:

        if "sig" in name.lower():
            continue

        if pattern.search(name):
            return name

    raise KeyError(
        f"Não achei a variável '{quantity}' no dataset "
        f"{info.get('id', '?')}.\n"
        f"Variáveis disponíveis: {names}"
    )


def fetch_variables(dataset_id, info, var_names, start, stop):
    """Baixa as variáveis via HAPI e devolve um DataFrame."""

    params = {
        "id": dataset_id,
        "parameters": ",".join(var_names),
        "time.min": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time.max": stop.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format": "csv",
    }

    r = requests.get(
        f"{HAPI_URL}/data",
        params=params,
        timeout=300,
    )

    r.raise_for_status()

    df = pd.read_csv(
        StringIO(r.text),
        header=None,
        names=["time"] + var_names,
    )

    df["time"] = (
        pd.to_datetime(df["time"], utc=True)
        .dt.tz_localize(None)
    )

    df = df.set_index("time")

    # Substitui valores de preenchimento por NaN
    fills = {
        p["name"]: p.get("fill")
        for p in info["parameters"]
    }

    for name in var_names:

        fill = fills.get(name)

        if fill is not None:
            try:
                df.loc[
                    df[name] == float(fill),
                    name
                ] = float("nan")

            except (ValueError, TypeError):
                pass

        df.loc[
            df[name].abs() >= 9.99e4,
            name
        ] = float("nan")

    return df


def load_data():
    """Baixa os dados necessários para os painéis selecionados."""

    start = pd.Timestamp(START_DATE)
    stop = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)

    main_id = get_dataset_id(
        RESOLUTION,
        DATA_VERSION,
    )

    print(f"Dataset principal: {main_id}")

    info_main = hapi_info(main_id)

    info_hourly = None

    wanted = {
        "main": [],
        "hourly": [],
    }

    for panel in PANELS:

        if panel not in PANEL_NEEDS:
            raise ValueError(
                f"Painel desconhecido: {panel!r}. "
                f"Opções: {list(PANEL_NEEDS)}"
            )

        for quantity, source in PANEL_NEEDS[panel]:

            if source == "hourly" and RESOLUTION == "hourly":
                source = "main"

            if source == "main":

                name = find_variable(
                    info_main,
                    quantity,
                )

            else:

                if info_hourly is None:
                    info_hourly = hapi_info(HOURLY_ID)

                name = find_variable(
                    info_hourly,
                    quantity,
                )

            if (quantity, name) not in wanted[source]:
                wanted[source].append((quantity, name))

    frames = {}

    if wanted["main"]:

        names = [
            n for _, n in wanted["main"]
        ]

        print(f"Baixando de {main_id}: {names}")

        df = fetch_variables(
            main_id,
            info_main,
            names,
            start,
            stop,
        )

        frames["main"] = df.rename(
            columns={
                n: q
                for q, n in wanted["main"]
            }
        )

    if wanted["hourly"]:

        names = [
            n for _, n in wanted["hourly"]
        ]

        print(f"Baixando de {HOURLY_ID}: {names}")

        df = fetch_variables(
            HOURLY_ID,
            info_hourly,
            names,
            start,
            stop,
        )

        frames["hourly"] = df.rename(
            columns={
                n: q
                for q, n in wanted["hourly"]
            }
        )

    return frames


def get_series(frames, quantity):
    """Retorna a série correspondente à grandeza solicitada."""

    for df in frames.values():

        if quantity in df.columns:
            return df[quantity]

    raise KeyError(quantity)


def add_icme_lines(fig, axes):
    """Adiciona linhas verticais das ICMEs atravessando a figura."""

    start = pd.Timestamp(START_DATE)
    stop = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)

    for label, arrival_str in ICME_ARRIVALS.items():

        arrival = pd.Timestamp(arrival_str)

        # Ignora eventos fora do intervalo representado
        if not (start <= arrival <= stop):
            continue

        # Converte a data para coordenadas da figura
        x_display = axes[-1].transData.transform(
            (mdates.date2num(arrival), 0)
        )[0]

        x_figure = fig.transFigure.inverted().transform(
            (x_display, 0)
        )[0]

        # Limites verticais da figura
        y_bottom = axes[-1].get_position().y0
        y_top = axes[0].get_position().y1

        # Linha vertical
        line = Line2D(
            [x_figure, x_figure],
            [y_bottom, y_top],
            transform=fig.transFigure,
            color=ICME_LINE_COLOR,
            linestyle=ICME_LINE_STYLE,
            linewidth=ICME_LINE_WIDTH,
            alpha=ICME_LINE_ALPHA,
            zorder=10,
        )

        fig.add_artist(line)

        # Rótulos das chegadas de ICME no topo do primeiro painel
        for arrival, label in ICME_ARRIVALS.items():

            arrival_time = pd.Timestamp(label)
            x_fraction = (
                (arrival_time - start).total_seconds()
                / (stop - start).total_seconds()
            )

            axes[0].text(
                x_fraction,
                ICME_LABEL_Y,
                arrival,
                transform=axes[0].transAxes,
                ha="center",
                va="bottom",
                fontsize=FONT_SIZE,
                color=ICME_LINE_COLOR,
                clip_on=False,
    )



def make_plot(frames):
    """Monta a figura com um painel por item de PANELS."""

    fig, axes = plt.subplots(
        len(PANELS),
        1,
        figsize=(
            FIGURE_WIDTH,
            PANEL_HEIGHT * len(PANELS) + 1,
        ),
        sharex=True,
    )

    if len(PANELS) == 1:
        axes = [axes]

    letters = "abcdefghij"

    for i, (ax, panel) in enumerate(
        zip(axes, PANELS)
    ):

        if panel == "b_gsm":

            ax.plot(
                get_series(frames, "bx"),
                color="tab:red",
                lw=0.8,
                label="Bx",
            )

            ax.plot(
                get_series(frames, "by"),
                color="tab:green",
                lw=0.8,
                label="By",
            )

            ax.plot(
                get_series(frames, "bz"),
                color="tab:blue",
                lw=0.8,
                label="Bz",
            )

            ax.axhline(
                0,
                color="gray",
                lw=0.5,
            )

            ax.set_ylabel(
                "B GSM [nT]",
                labelpad=Y_LABEL_PAD,
            )

            ax.legend(
                loc="upper right",
                ncol=3,
                fontsize=FONT_SIZE,
                frameon=False,
            )

        elif panel == "speed":

            ax.plot(
                get_series(frames, "speed"),
                color="k",
                lw=0.8,
            )

            ax.set_ylabel(
                "V [km/s]",
                labelpad=Y_LABEL_PAD,
            )

        elif panel == "pdyn":

            ax.plot(
                get_series(frames, "pdyn"),
                color="k",
                lw=0.8,
            )

            ax.set_ylabel(
                "Pdyn [nPa]",
                labelpad=Y_LABEL_PAD,
            )

        elif panel == "ae":

            ax.plot(
                get_series(frames, "ae"),
                color="k",
                lw=0.8,
            )

            ax.set_ylabel(
                "AE [nT]",
                labelpad=Y_LABEL_PAD,
            )

        elif panel == "SYM_H":

            ax.plot(
                get_series(frames, "SYM_H"),
                color="k",
                lw=1.2,
                drawstyle="steps-mid",
            )

            ax.axhline(
                0,
                color="gray",
                lw=0.5,
            )

            ax.set_ylabel(
                "SYM_H [nT]",
                labelpad=Y_LABEL_PAD,
            )

        ax.grid(alpha=0.3)

        # Identificação dos painéis
        ax.text(
            0.01,
            0.92,
            f"({letters[i]})",
            transform=ax.transAxes,
            va="top",
            fontweight="bold",
            fontsize=FONT_SIZE,
        )

    # -----------------------------------------------------------------
    # Eixo temporal
    # -----------------------------------------------------------------

    start = pd.Timestamp(START_DATE)
    stop = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)

    axes[-1].set_xlim(start, stop)

    axes[-1].xaxis.set_major_locator(
        mdates.DayLocator()
    )

    axes[-1].xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m")
    )

    axes[-1].xaxis.set_minor_locator(
        mdates.HourLocator(
            byhour=[6, 12, 18]
        )
    )

    axes[-1].set_xlabel("Data (UT)")

    # -----------------------------------------------------------------
    # Título geral
    # -----------------------------------------------------------------

    fig.suptitle(
        f"OMNI – {START_DATE} to {END_DATE}",
        y=TITLE_Y,
        fontsize=FONT_SIZE,
    )

    # -----------------------------------------------------------------
    # Ajuste do layout e alinhamento dos labels Y
    # -----------------------------------------------------------------

    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )

    if Y_LABEL_ALIGNMENT:

        fig.align_ylabels(axes)

        # Atualiza as posições dos elementos gráficos
        fig.canvas.draw()

    # -----------------------------------------------------------------
    # Linhas verticais das ICMEs
    # -----------------------------------------------------------------

    add_icme_lines(fig, axes)

    return fig


def main():

    frames = load_data()

    fig = make_plot(frames)

    if SAVE_FIGURE:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = OUTPUT_DIR / FIGURE_NAME

        fig.savefig(
            path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )

        print(f"Figura salva em: {path}")

    if SHOW_FIGURE:
        plt.show()


if __name__ == "__main__":
    main()

#%%
