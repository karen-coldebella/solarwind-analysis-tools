"""Location of the data and figure folders on the current computer.

Each folder is looked up in this order:

1. environment variable (``SOLARWIND_DATA_DIR`` / ``SOLARWIND_FIGURES_DIR``);
2. ``local_paths.toml`` in the repository root (not versioned, one per computer);
3. the default, ``Data/`` and ``Figures/`` in the repository root.
"""

import os
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_PATHS_FILE = REPO_ROOT / "local_paths.toml"


def resolve_dir(env_var, key, default, local_file=LOCAL_PATHS_FILE):
    """Return the folder configured for ``key`` as an absolute path.

    Relative paths are taken from the repository root and ``~`` is expanded.
    """
    value = os.environ.get(env_var)

    if not value and local_file.is_file():
        # utf-8-sig: Windows editors may add a BOM, which tomllib rejects
        value = tomllib.loads(local_file.read_text(encoding="utf-8-sig")).get(key)

    return (REPO_ROOT / Path(value or default).expanduser()).resolve()


DATA_DIR = resolve_dir("SOLARWIND_DATA_DIR", "data_dir", "Data")
FIGURES_DIR = resolve_dir("SOLARWIND_FIGURES_DIR", "figures_dir", "Figures")
