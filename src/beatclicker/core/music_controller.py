"""
Music controller for BeatClicker.

This module contains the MusicController Actor, which manages all runtime
musical state: beat timing, pattern generation, and phrase tracking.
This state is not saved between sessions.

Classes:
- MusicController: Actor coordinating beat tracking and pattern generation
"""

from typing import Dict, List, Optional

from beatclicker.core.beat import Beat
from beatclicker.core.beat_tracker import BeatTracker, ClickResult
from beatclicker.core.pattern_manager import PatternManager
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine import engine

# Default tempo
DEFAULT_BPM = 120.0


class MusicController(GameElement):
    """
    Actor coordinating musical timing and pattern generation.

    Contains the beat tracker and pattern manager. Calibration offset
    is passed in from PlayerState at construction to configure the
    beat tracker.

    Publishes beat_resolved events when beats resolve.

    :ivar beat_tracker: Central timing authority
    :vartype beat_tracker: BeatTracker
    :ivar pattern_manager: Musical pattern generation
    :vartype pattern_manager: PatternManager
    :ivar broadcaster: Component for publishing beat_resolved events
    :vartype broadcaster: Broadcaster or None
    :ivar audio_system: Audio system for playing instrument sounds
    :vartype audio_system: AudioSystem or None
    """

    def __init__(
        self,
        bpm: float = DEFAULT_BPM,
        calibration_offset: float = 0.0,
        name: str | None = None
    ) -> None:
        """
        Initialize music controller.

        :param bpm: Beats per minute. Defaults to 120.
        :type bpm: float
        :param calibration_offset: Calibration offset in ms from PlayerState.
        :type calibration_offset: float
        :param name: Human-readable name. Defaults to "MusicController".
        :type name: str or None
        """
        super().__init__(name)
        self.beat_tracker = BeatTracker(bpm=bpm, offset_ms=calibration_offset)
        self.pattern_manager = PatternManager()
        self.broadcaster: Broadcaster | None = None
        self.audio_system = None

    def _on_set_up(self) -> None:
        """
        Initialize after registration with the Engine.

        Set up broadcaster component and register for beat resolution events.
        Looks up AudioSystem for sound playback.
        """
        dispatcher = engine.event_dispatcher
        self.broadcaster = Broadcaster(dispatcher)
        self.add_component(self.broadcaster)

        self.audio_system = engine.get_system_by_name("BCAudioSystem")

        # Register internal callback to convert beat tracker callbacks to events
        self.beat_tracker.register_resolve_listener(self._on_beat_resolve)

    def update(self, dt: float) -> None:
        """
        Advance time for all musical components.

        :param dt: Elapsed time in seconds
        :type dt: float
        """
        # Convert to milliseconds for internal beat tracking
        dt_ms = dt * 1000.0
        self.beat_tracker.update(dt_ms)

    def evaluate_click(self) -> ClickResult:
        """
        Evaluate a click against the current beat.

        :returns: The click timing result
        :rtype: ClickResult
        """
        return self.beat_tracker.evaluate_click()

    def _on_beat_resolve(
        self,
        beat: Beat,
        had_successful_click: bool,
        had_wrong_click: bool
    ) -> None:
        """
        Internal callback for beat resolution.

        Publishes beat_resolved event when beat tracker resolves a beat.

        :param beat: The resolved beat object
        :type beat: Beat
        :param had_successful_click: Whether a successful click occurred
        :type had_successful_click: bool
        :param had_wrong_click: Whether a wrong click occurred
        :type had_wrong_click: bool
        """
        if self.broadcaster is not None:
            self.broadcaster.publish(
                "beat_resolved",
                beat=beat,
                had_successful_click=had_successful_click,
                had_wrong_click=had_wrong_click
            )

    # Melodic instruments in playback order (lead first, then harmonies)
    _MELODIC_INSTRUMENT_ORDER = ["trumpet", "violin"]

    def play_beat_sounds(self, beat: Beat, inventory: Dict[str, int]) -> None:
        """
        Play instrument sounds for a resolved beat.

        Generates notes via the pattern manager based on owned instruments
        and plays them through the audio system. Does nothing if audio is
        unavailable or no instruments are owned.

        :param beat: The beat that triggered playback
        :type beat: Beat
        :param inventory: Player inventory mapping instrument ID to count
        :type inventory: Dict[str, int]
        """
        if self.audio_system is None or not self.audio_system.is_initialized():
            return

        owned = {inst_id for inst_id, count in inventory.items() if count > 0}
        if not owned:
            return

        beat_notes = self.pattern_manager.get_notes_for_beat(beat.beat_id, owned)

        # Note duration: slightly less than beat interval for separation
        duration_ms = self.beat_interval * 0.8

        for drum_hit in beat_notes.drum_hits:
            self.audio_system.play_instrument(
                "drum",
                duration_ms,
                note=drum_hit.note,
                velocity=drum_hit.velocity
            )

        for i, melodic_note in enumerate(beat_notes.melodic_notes):
            if i < len(self._MELODIC_INSTRUMENT_ORDER):
                self.audio_system.play_instrument(
                    self._MELODIC_INSTRUMENT_ORDER[i],
                    duration_ms,
                    note=melodic_note.note,
                    velocity=melodic_note.velocity
                )

    def get_beats(self) -> List[Beat]:
        """
        Return the list of active beats.

        :returns: List of beats
        :rtype: List[Beat]
        """
        return self.beat_tracker.get_beats()

    def get_current_beat(self) -> Optional[Beat]:
        """
        Return the beat closest to center.

        :returns: The current beat, or None if no beats active
        :rtype: Optional[Beat]
        """
        return self.beat_tracker.get_current_beat()

    @property
    def bpm(self) -> float:
        """Return the current tempo."""
        return self.beat_tracker.bpm

    @property
    def beat_interval(self) -> float:
        """Return the beat interval in milliseconds."""
        return self.beat_tracker.beat_interval_ms

    @property
    def early_window(self) -> float:
        """Return the early timing window size in milliseconds."""
        return self.beat_tracker.early_window_ms

    @property
    def late_window(self) -> float:
        """Return the late timing window size in milliseconds."""
        return self.beat_tracker.late_window_ms

    @property
    def perfect_window(self) -> float:
        """Return the perfect timing window size in milliseconds."""
        return self.beat_tracker.perfect_window_ms

    @property
    def calibration_offset(self) -> float:
        """Return the current calibration offset."""
        return self.beat_tracker.offset_ms

    @calibration_offset.setter
    def calibration_offset(self, value: float) -> None:
        """Set the calibration offset."""
        self.beat_tracker.set_offset(value)

    def set_bpm(self, bpm: float) -> None:
        """
        Change the tempo.

        :param bpm: New beats per minute
        :type bpm: float
        """
        self.beat_tracker.set_bpm(bpm)

    def get_bpm(self) -> float:
        """
        Return the current tempo.

        :returns: Beats per minute
        :rtype: float
        """
        return self.beat_tracker.get_bpm()

    def set_offset(self, offset_ms: float) -> None:
        """
        Set the calibration offset.

        :param offset_ms: Calibration offset in milliseconds
        :type offset_ms: float
        """
        self.beat_tracker.set_offset(offset_ms)

    def get_offset(self) -> float:
        """
        Return the current calibration offset.

        :returns: Calibration offset in milliseconds
        :rtype: float
        """
        return self.beat_tracker.get_offset()
