"""
Game configuration paths for BeatClicker.

This module centralizes file paths for game configuration files.
Paths are relative to the project root directory.

Constants:
- INSTRUMENTS_CONFIG_PATH: Path to instruments configuration JSON
"""

from pathlib import Path

DEFAULT_SAVE_PATH = Path("saves/beatclicker_save.json")
SOUNDFONT_PATH = Path("assets/audio/FluidR3_GM/FluidR3_GM.sf2")
INSTRUMENTS_CONFIG_PATH = Path("config/instruments.json")