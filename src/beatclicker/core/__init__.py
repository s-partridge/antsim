"""
Core game logic for BeatClicker.

This module contains the game logic layer, which is independent of PyGame
and can be unit tested without a display.

Actors (game entities with behavior):
- ChainTracker: Tracks consecutive successful clicks and multipliers
- MusicController: Coordinates beat tracking and pattern generation
- PlayerController: Handles user input and action routing
- Store: Manages instrument purchases and pricing logic

State (pure data):
- PlayerState: Persistent player data (currency, inventory, calibration)
- SessionState: Runtime session data (not persisted)

Classes:
- Beat: An individual beat object with position and state
- BeatState: Enum representing beat lifecycle states
- ClickResult: Enum representing the result of a click evaluation
- BeatTracker: Central timing authority managing beats and evaluation
- SaveManager: Handles saving and loading player state
- Scale: Musical scale with note generation and membership checking
- ScaleType: Enum of available musical scale types
- MeasureTracker: Tracks beat position within measures
- PhraseTracker: Tracks measure position within phrases
- TimeSignature: Named tuple representing a time signature
- PatternManager: Orchestrates pattern selection and note generation
- PatternMode: Enum of melodic pattern selection modes
- ChordProgression: Defines chord sequence across a phrase
- DrumPattern: Maps beat positions to drum hits
- MelodicPattern: Maps beat positions to scale degrees
- DrumHit: A single drum note with velocity
- MelodicNote: A single melodic note with velocity
- BeatNotes: Complete note data for a single beat
- Instrument: Complete instrument definition with economy and audio properties

Functions:
- load_catalog: Load instrument definitions from config
"""

from beatclicker.core.beat import Beat, BeatState
from beatclicker.core.beat_tracker import BeatTracker, ClickResult
from beatclicker.core.chain_tracker import ChainTracker
from beatclicker.core.player_state import PlayerState
from beatclicker.core.music_controller import MusicController
from beatclicker.core.player_controller import PlayerController
from beatclicker.core.store import Store
from beatclicker.core.session_state import SessionState
from beatclicker.core.save_manager import SaveManager
from beatclicker.core.music_theory import Scale, ScaleType
from beatclicker.core.measure_tracker import (
    MeasureTracker, PhraseTracker, TimeSignature, TIME_4_4, TIME_3_4
)
from beatclicker.core.pattern_manager import (
    PatternManager, PatternMode, ChordProgression,
    DrumPattern, MelodicPattern, DrumHit, MelodicNote, BeatNotes
)
from beatclicker.core.instrument import Instrument
from beatclicker.core.catalog import load_catalog

__all__ = [
    "Beat",
    "BeatNotes",
    "BeatState",
    "BeatTracker",
    "ChordProgression",
    "ClickResult",
    "ChainTracker",
    "DrumHit",
    "DrumPattern",
    "Instrument",
    "load_catalog",
    "MeasureTracker",
    "MelodicNote",
    "MelodicPattern",
    "MusicController",
    "PatternManager",
    "PatternMode",
    "PhraseTracker",
    "PlayerController",
    "PlayerState",
    "SaveManager",
    "Scale",
    "ScaleType",
    "SessionState",
    "Store",
    "TIME_3_4",
    "TIME_4_4",
    "TimeSignature",
]
