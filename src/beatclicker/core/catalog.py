"""
Instrument catalog for BeatClicker.

This module provides the game's static instrument definitions, loaded from
configuration at startup. The catalog is immutable during gameplay.

Functions:
- load_catalog(): Load all instrument definitions from config
"""

import json
from pathlib import Path
from typing import Dict, Optional

from beatclicker.core import config
from beatclicker.core.instrument import Instrument


def load_catalog(config_path: Optional[Path] = None) -> Dict[str, Instrument]:
    """
    Load the instrument catalog from configuration.

    Reads the instruments configuration file and constructs Instrument
    objects for each entry.

    :param config_path: Path to config file. Defaults to INSTRUMENTS_CONFIG_PATH.
    :type config_path: Optional[Path]
    :returns: Dictionary mapping instrument ID to Instrument object
    :rtype: Dict[str, Instrument]
    :raises FileNotFoundError: If the configuration file does not exist
    :raises json.JSONDecodeError: If the configuration file is invalid JSON
    """
    path = config_path or config.INSTRUMENTS_CONFIG_PATH

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    catalog: Dict[str, Instrument] = {}

    for entry in data.get("instruments", []):
        instrument = Instrument.from_dict(entry)
        catalog[instrument.id] = instrument

    return catalog
