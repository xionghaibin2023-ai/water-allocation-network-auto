"""rowas_auto: Rule-based automated construction of water-allocation networks."""

from .config import DEFAULT_CONFIG, load_config
from .network import SHIFT_SEA_TO_ENDO, TERMINAL_UID, discharge_dag, river_branches
from .paths import DataPaths, resolve_paths

__version__ = "1.0.0"
__all__ = [
    "DEFAULT_CONFIG",
    "DataPaths",
    "SHIFT_SEA_TO_ENDO",
    "TERMINAL_UID",
    "discharge_dag",
    "load_config",
    "resolve_paths",
    "river_branches",
]
