# Solar Wind Analysis Tools

[![tests](https://github.com/karen-coldebella/solarwind-analysis-tools/actions/workflows/tests.yml/badge.svg)](https://github.com/karen-coldebella/solarwind-analysis-tools/actions/workflows/tests.yml)

Python tools to study how the solar wind drives geomagnetic storms and the Earth's
radiation belts, using public NASA data from OMNI and the Van Allen Probes (RBSP).

![Van Allen Probe B during the storm of 2 October 2013](docs/images/rbsp_b_storm_2013-10-02.png)

*Van Allen Probe B, 2–3 October 2013. From top to bottom: SYM-H index, electron density,
ULF wave power (compressional magnetic and poloidal electric), chorus wave power and wave
normal angle, EMIC wave power, and 2.00 MeV electron pitch-angle distribution.*

## What it does

| Script | Result | Data |
|---|---|---|
| `Scripts/VanAllenProbes/rbsp_multipanel.py` | Waves and energetic electrons seen by one probe | Downloaded from CDAWeb |
| `Scripts/VanAllenProbes/rbsp_mageis_multipanel.py` | MagEIS electrons with chorus, EMIC and ULF waves in five panels | Downloaded from CDAWeb |
| `Scripts/SolarWind/precipitation_solar_wind_omni.py` | Solar wind and geomagnetic indices (SME, SML, Kp, SYM-H), with ICME arrivals marked | Downloaded from CDAWeb and SuperMAG |
| `Scripts/SolarWind/interplanetary_events.py` | Table of the CMEs, shocks, ICMEs, high speed streams, storms and radiation belt enhancements of a period | Downloaded from DONKI, Richardson & Cane and CDAWeb |
| `Scripts/SolarWind/omni_solarwind_analysis.py` | Nine solar wind parameters, including plasma beta and alpha ratio | Local OMNI file |

<table>
<tr>
<td width="50%"><img src="docs/images/omni_icmes_2015-06.png" alt="Solar wind and geomagnetic indices, June 2015"></td>
<td width="50%"><img src="docs/images/omni_icme_2014-12-21.png" alt="Solar wind parameters, December 2014"></td>
</tr>
<tr>
<td>Three ICME arrivals, June 2015</td>
<td>ICME of 21 December 2014</td>
</tr>
</table>

## Installation

Requires [conda](https://docs.conda.io/). The same commands work on Windows and macOS:

```bash
git clone https://github.com/karen-coldebella/solarwind-analysis-tools.git
cd solarwind-analysis-tools
conda env create -f environment.yml
conda activate solarwind-analysis-tools
```

## Usage

This example downloads its own data:

```bash
python Scripts/SolarWind/precipitation_solar_wind_omni.py
```

The SME and SML indices need a free [SuperMAG](https://supermag.jhuapl.edu/) account: copy
`local_paths.example.toml` to `local_paths.toml` and fill in `supermag_user`. Without an account,
replace `"sme", "sml"` with `"ae"` in `PANELS`.

Downloads are saved in `Data/SolarWind/` and reused, so a period already downloaded can be plotted
offline. Periods that ended less than 60 days before the download are updated once a day. Set
`REFRESH_DATA = True` in the script to download everything again.

Figures are saved in `Figures/`. The period, the panels and the probe are set at the top of each script.

`omni_solarwind_analysis.py` reads a file from `Data/OMNI/`. Download
[`omni_hro2_1min_20141201_v01.cdf`](https://cdaweb.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hro2_1min/2014/)
there before running it.

### Events of a period

```bash
python Scripts/SolarWind/interplanetary_events.py 2015-07-20 2015-07-26
```

Prints a summary and saves a table in `Data/Events/`, with the source of each event. When reading it:

- An event missing from one source may still have happened. The storm of 23 July 2015
  (Dst −72 nT) is found in OMNI but is not in DONKI.
- DONKI shocks and streams are timed at the L1 spacecraft, not at the Earth.
- DONKI radiation belt enhancements are alerts from geostationary orbit (GOES).

Downloads are reused for 30 days, or one day for recent periods; `--refresh` forces new ones.

The reading, signal processing and plotting code shared by the scripts is in `src/solarwind_tools/`.

### Using other folders

To keep data and figures elsewhere, such as a synced drive, copy `local_paths.example.toml`
to `local_paths.toml` and edit it. Git ignores this file, so each computer keeps its own.

## Tests

```bash
python -m pytest
```

The tests need neither data files nor an internet connection.
GitHub Actions runs them on macOS and Windows.

## Data sources

[NASA CDAWeb](https://cdaweb.gsfc.nasa.gov/): OMNI (solar wind and geomagnetic indices) and
Van Allen Probes EMFISIS, EFW and ECT (MagEIS, REPT). Data files are not stored in this repository.

[SuperMAG](https://supermag.jhuapl.edu/): SME and SML indices (cite
[Newell & Gjerloev, 2011](https://doi.org/10.1029/2011JA016779) and follow the SuperMAG rules of the road).

[CCMC DONKI](https://ccmc.gsfc.nasa.gov/DONKI/): space weather events.

[Richardson & Cane](https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm): near-Earth ICMEs
(cite DOI [10.7910/DVN/C2MHTH](https://doi.org/10.7910/DVN/C2MHTH)).

## Author

**Karen Ferreira** · karen.coldebella@gmail.com

## License

[MIT](LICENSE)
