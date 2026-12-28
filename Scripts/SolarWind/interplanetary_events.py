#!/usr/bin/env python
"""
interplanetary_events.py
------------------------
Lista as estruturas interplanetárias e os seus efeitos em um período,
juntando três fontes (cada linha da tabela diz de qual veio):

  - DONKI: CMEs, choques, feixes rápidos (HSS), tempestades, aumentos do
    cinturão de radiação (RBE), magnetopausa, SEPs e flares.
  - Richardson & Cane: ICMEs próximas à Terra.
  - OMNI horário: tempestades identificadas por Dst e Kp.

Uso:
  python Scripts/SolarWind/interplanetary_events.py 2015-07-20 2015-07-26

Sem datas, ou na janela interativa do VS Code, usa START_DATE e END_DATE abaixo.

Atenção:
  - Horários em UT. Os choques e HSS do DONKI são os do satélite em L1
    (coluna observed_at) e não da chegada à Terra.
  - O RBE do DONKI é um alerta em órbita geoestacionária (GOES). A ausência
    dele não descarta aumento em L menor.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from solarwind_tools import events as ev
from solarwind_tools.config import DATA_DIR

# =============================================================================
# CONFIGURAÇÕES (edite esta seção)
# =============================================================================

START_DATE = "2015-07-20"
END_DATE = "2015-07-26"  # incluído

# Dias antes do período em que se procuram as CMEs que chegaram nele
CME_TRANSIT_DAYS = 6

# Critérios de tempestade no OMNI (basta um deles); 4.7 equivale a Kp = 5-
STORM_DST_MAX = -50
STORM_KP_MIN = 4.7

# Os catálogos são revisados: depois desse prazo são baixados de novo
CACHE_MAX_AGE_DAYS = 30
# Períodos recentes ainda recebem eventos novos: cache de um dia
RECENT_PERIOD_DAYS = 90
RECENT_CACHE_MAX_AGE_DAYS = 1

CACHE_DIR = DATA_DIR / "Events" / "cache"
OUTPUT_DIR = DATA_DIR / "Events"

# Início dos registros regulares; antes disso, "nenhum registro" não diz nada
CATALOGUE_START = {ev.DONKI: "2010-07-01", ev.RICHARDSON_CANE: "1996-01-01"}

TYPE_NAMES = {
    "CME": "CME (no Sol)",
    "IPS": "Choque interplanetário",
    "HSS": "Feixe rápido (HSS)",
    "GST": "Tempestade geomagnética",
    "RBE": "Aumento do cinturão (RBE)",
    "MPC": "Cruzamento da magnetopausa",
    "SEP": "Partículas energéticas (SEP)",
    "FLR": "Flare",
    "ICME": "ICME",
}

# =============================================================================
# FUNÇÕES
# =============================================================================


def parse_arguments():
    parser = argparse.ArgumentParser(description="Eventos interplanetários de um período.")
    parser.add_argument("start", nargs="?", default=START_DATE, help="data inicial, AAAA-MM-DD")
    parser.add_argument("end", nargs="?", default=END_DATE, help="data final, incluída")
    parser.add_argument("--refresh", action="store_true", help="ignora o cache e baixa de novo")
    # Na janela interativa (Jupyter), os argumentos são do kernel, não do script
    in_kernel = Path(sys.argv[0]).name.startswith("ipykernel_launcher")
    args = parser.parse_args([] if in_kernel else None)
    try:
        args.start = pd.to_datetime(args.start, format="%Y-%m-%d")
        args.end = pd.to_datetime(args.end, format="%Y-%m-%d")
    except ValueError:
        parser.error("use datas no formato AAAA-MM-DD")
    if args.end < args.start:
        parser.error("a data final é anterior à inicial")
    return args


def fetch_all(start, stop, max_age):
    """Baixa tudo em paralelo. Devolve (resultados, erros) por consulta."""
    before = start - pd.Timedelta(days=CME_TRANSIT_DAYS)
    day = pd.Timedelta(days=1)
    results, errors = {}, {}

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {
            (ev.DONKI, t): pool.submit(ev.fetch_donki, t, before, stop, CACHE_DIR, max_age)
            for t in ev.DONKI_TYPES
        }
        jobs[ev.RICHARDSON_CANE, "ICME"] = pool.submit(ev.fetch_icmes, CACHE_DIR, max_age)
        # um dia a mais de cada lado, para não cortar tempestades na borda
        jobs[ev.OMNI, "GST"] = pool.submit(
            ev.fetch_omni_hourly, start - day, stop + day, CACHE_DIR, max_age)

        for key, job in jobs.items():
            try:
                results[key] = job.result()
            except Exception as error:  # uma fonte fora do ar não impede as outras
                errors[key] = error
    return results, errors


def print_event(event):
    end = "" if pd.isna(event["end"]) else f" até {event['end']:%d/%m %H:%M}"
    place = f"  ({event['observed_at']})" if event["observed_at"] else ""
    print(f"  {event['start']:%Y-%m-%d %H:%M}{end}  [{event['source']}]  "
          f"{TYPE_NAMES[event['type']]}{place}")
    for text in (event["details"], event["note"]):
        if text:
            print(f"      {text}")


def print_coverage(counts, errors, icmes, rejected, omni, stop):
    """Mostra o que cada fonte respondeu, separando 'nenhum' de 'falhou'."""
    print("\nO QUE CADA FONTE REGISTROU")
    for (source, type_), count in counts.items():
        if (source, type_) in errors:
            status = f"CONSULTA FALHOU ({type(errors[source, type_]).__name__})"
        elif source == ev.OMNI and omni[["Dst", "Kp"]].isna().all(axis=None):
            status = "sem dados de Dst e Kp no período"
        else:
            status = str(count) if count else "nenhum registro"
        print(f"  {source:<18} {TYPE_NAMES[type_]:<30} {status}")

    if icmes:
        last = max(e["start"] for e in icmes)
        if stop > last:
            print(f"  AVISO: a lista de Richardson & Cane pode não cobrir todo o período; "
                  f"a última ICME é de {last:%Y-%m-%d}")
    if rejected:
        print(f"  Linhas ilegíveis na lista de Richardson & Cane: {len(rejected)}")
        for cells in rejected:
            print(f"      {' | '.join(cells[:3])}")
    if omni is not None:
        for column in ("speed", "Bz", "Dst", "Kp"):
            print(f"  Cobertura do OMNI, {column}: {omni[column].notna().mean():.0%}")
    print("  'Nenhum registro' quer dizer que a fonte não listou, não que não ocorreu.")


def print_omni_summary(omni):
    print("\nEXTREMOS NO PERÍODO (OMNI, médias horárias)")
    for column, label, unit, method in (
        ("speed", "Velocidade máxima", "km/s", "max"),
        ("density", "Densidade máxima", "cm-3", "max"),
        ("B", "Campo total máximo", "nT", "max"),
        ("Bz", "Bz mínimo (GSM)", "nT", "min"),
        ("Dst", "Dst mínimo", "nT", "min"),
        ("Kp", "Kp máximo", "", "max"),
    ):
        values = omni[column].dropna()
        if values.empty:
            print(f"  {label:<20} sem dados")
        else:
            print(f"  {label:<20} {getattr(values, method)():7.1f} {unit:<5} "
                  f"{getattr(values, 'idx' + method)():%Y-%m-%d %Hh}")


def main():
    args = parse_arguments()
    start, stop = args.start, args.end + pd.Timedelta(days=1)
    print(f"Período: {start:%Y-%m-%d} a {args.end:%Y-%m-%d} (UT)")

    for source, first in CATALOGUE_START.items():
        if start < pd.Timestamp(first):
            print(f"AVISO: {source} tem poucos ou nenhum registro antes de {first}")

    recent = stop > pd.Timestamp.now() - pd.Timedelta(days=RECENT_PERIOD_DAYS)
    max_age = RECENT_CACHE_MAX_AGE_DAYS if recent else CACHE_MAX_AGE_DAYS
    results, errors = fetch_all(start, stop, 0 if args.refresh else max_age)
    if len(errors) == len(ev.DONKI_TYPES) + 2:
        raise SystemExit(f"Nenhuma fonte respondeu: {next(iter(errors.values()))}")

    icmes, rejected = results.get((ev.RICHARDSON_CANE, "ICME"), ([], []))
    omni_padded = results.get((ev.OMNI, "GST"))
    storms = [] if omni_padded is None else ev.find_storms(
        omni_padded, STORM_DST_MAX, STORM_KP_MIN)
    donki = [e for (source, _), found in results.items() if source == ev.DONKI for e in found]

    everything = donki + icmes + storms
    # Sem catálogo do DONKI na época, a ausência de um evento nele não diz nada
    donki_exists = start >= pd.Timestamp(CATALOGUE_START[ev.DONKI])
    ev.add_cross_checks(everything, donki_ok=[
        t for source, t in results if source == ev.DONKI and donki_exists])
    selected = [e for e in everything if ev.overlaps(e, start, stop)]

    # Cadeias com algum efeito no período; a causa pode ser anterior a ele
    chains = [c for c in ev.event_chains(donki)
              if any(ev.overlaps(e, start, stop) for e in c if e["type"] != "CME")]
    for chain in chains:
        for event in chain:
            if not any(event is e for e in selected):
                event["note"] = "before the period, linked to an event in it"
                selected.append(event)

    print("\nEVENTOS EM 1 UA E NA TERRA")
    near_earth = sorted((e for e in selected if e["type"] not in ("CME", "FLR")),
                        key=lambda e: e["start"])
    for event in near_earth:
        print_event(event)
    if not near_earth:
        print("  nenhum registro")

    print("\nCADEIAS DE CAUSA E EFEITO (ligações do DONKI)")
    for chain in chains:
        print("  " + " -> ".join(f"{e['type']} {e['start']:%d/%m %H:%M}" for e in chain))
    if not chains:
        print("  nenhuma ligação registrada")

    omni = None
    if omni_padded is not None:
        omni = omni_padded[(omni_padded.index >= start) & (omni_padded.index < stop)]
        print_omni_summary(omni)

    counts = {
        key: sum(e["source"] == key[0] and e["type"] == key[1] and ev.overlaps(e, start, stop)
                 for e in everything)
        for key in [*((ev.DONKI, t) for t in ev.DONKI_TYPES),
                    (ev.RICHARDSON_CANE, "ICME"), (ev.OMNI, "GST")]
    }
    print_coverage(counts, errors, icmes, rejected, omni, stop)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"events_{start:%Y-%m-%d}_{args.end:%Y-%m-%d}.csv"
    ev.to_table(selected).to_csv(output, index=False, encoding="utf-8-sig",
                                 date_format="%Y-%m-%d %H:%M")
    print(f"\nTabela salva em: {output}")


if __name__ == "__main__":
    main()
