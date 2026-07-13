"""
Beat tracking and timing evaluation for BeatClicker.

This module provides the central timing authority that manages beats
as objects, tracks their positions, and evaluates click timing.

Classes:
- ClickResult: Enum representing click timing evaluation results
- BeatTracker: Central beat manager and timing authority
"""

from enum import Enum, auto
from typing import Callable, List, Optional

from beatclicker.core.beat import Beat, BeatState


class ClickResult(Enum):
    """
    Result of evaluating a click against a beat.

    :cvar PERFECT: Click within the perfect window
    :cvar GOOD: Click within the timing window but outside perfect
    :cvar EARLY: Click before the timing window (wrong click)
    :cvar LATE: Click after the timing window (wrong click)
    :cvar IGNORED: Click while beat is approaching, no effect
    """

    PERFECT = auto()
    GOOD = auto()
    EARLY = auto()
    LATE = auto()
    IGNORED = auto()


# Default timing window sizes (milliseconds from beat center)
PERFECT_WINDOW_MS = 40
EARLY_WINDOW_MS = 120  # Window before center where clicks are valid (GOOD)
LATE_WINDOW_MS = 40    # Window after center where clicks are valid (GOOD)

# Active zone scales with tempo (fraction of beat interval)
# When a beat enters the active zone, clicks are evaluated. Outside the
# active zone, clicks are ignored (safe). Inside active zone but outside
# timing window, clicks are EARLY misses.
ACTIVE_ZONE_FRACTION = 0.7   # 70% of beat interval
ACTIVE_ZONE_MIN_MS = 200     # Minimum for fast tempos
ACTIVE_ZONE_MAX_MS = 600     # Maximum for slow tempos

# How many milliseconds ahead to spawn beats
SPAWN_LOOKAHEAD_MS = 2000.0


class BeatTracker:
    """
    Central beat manager and timing authority.

    Manages a queue of Beat objects approaching the target. Handles
    beat spawning, position updates, state transitions, and click
    evaluation.

    :ivar bpm: Beats per minute
    :vartype bpm: float
    :ivar beat_interval_ms: Time between beats in milliseconds
    :vartype beat_interval_ms: float
    :ivar offset_ms: Calibration offset for click evaluation
    :vartype offset_ms: float
    :ivar beats: List of active beats
    :vartype beats: List[Beat]
    :ivar next_beat_id: ID to assign to next spawned beat
    :vartype next_beat_id: int
    :ivar resolve_listeners: Callbacks for beat resolution
    :vartype resolve_listeners: List[Callable[[Beat, bool, bool], None]]
    """

    def __init__(self, bpm: float = 120.0,
                 perfect_window_ms: int = PERFECT_WINDOW_MS,
                 early_window_ms: int = EARLY_WINDOW_MS,
                 late_window_ms: int = LATE_WINDOW_MS,
                 offset_ms: float = 0.0) -> None:
        """
        Initialize the beat tracker.

        :param bpm: Beats per minute. Defaults to 120.
        :type bpm: float
        :param perfect_window_ms: Perfect timing window in ms. Defaults to 50.
        :type perfect_window_ms: int
        :param early_window_ms: Window before center in ms. Defaults to 150.
        :type early_window_ms: int
        :param late_window_ms: Window after center in ms. Defaults to 50.
        :type late_window_ms: int
        :param offset_ms: Calibration offset in ms. Defaults to 0.
        :type offset_ms: float
        """
        self.bpm = bpm
        self.beat_interval_ms = 60000.0 / bpm
        self.offset_ms = offset_ms

        # Timing windows (where clicks are GOOD/PERFECT)
        self.perfect_window_ms = perfect_window_ms
        self.early_window_ms = early_window_ms
        self.late_window_ms = late_window_ms

        # Active zone (when beat enters this zone, clicks are evaluated;
        # outside timing window = EARLY miss, inside = GOOD/PERFECT)
        self.active_zone_ms = self._calculate_active_zone()

        # Beat management
        self.beats: List[Beat] = []
        self.next_beat_id = 0
        self.time_since_last_spawn_ms = 0.0

        # Listeners: callback(beat, had_successful_click, had_wrong_click)
        self.resolve_listeners: List[Callable[[Beat, bool, bool], None]] = []

        # Spawn initial beats
        self._spawn_initial_beats()

    def _calculate_active_zone(self) -> float:
        """
        Calculate the active zone size based on current tempo.

        The active zone scales with beat interval, bounded by min/max values.
        When a beat enters the active zone, clicks are evaluated. Outside
        the timing window results in EARLY miss; inside results in GOOD/PERFECT.

        :returns: Active zone size in milliseconds
        :rtype: float
        """
        scaled = self.beat_interval_ms * ACTIVE_ZONE_FRACTION
        return max(ACTIVE_ZONE_MIN_MS, min(ACTIVE_ZONE_MAX_MS, scaled))

    def _spawn_initial_beats(self) -> None:
        """
        Spawn beats to fill the lookahead window at startup.
        """
        time_offset = 0.0
        while time_offset < SPAWN_LOOKAHEAD_MS:
            self._spawn_beat(time_offset + self.beat_interval_ms)
            time_offset += self.beat_interval_ms

    def _spawn_beat(self, time_until_center_ms: float) -> Beat:
        """
        Create and add a new beat.

        :param time_until_center_ms: Time until beat reaches center
        :type time_until_center_ms: float
        :returns: The newly created beat
        :rtype: Beat
        """
        beat = Beat(self.next_beat_id, time_until_center_ms)
        self.next_beat_id += 1
        self.beats.append(beat)
        return beat

    def set_bpm(self, bpm: float) -> None:
        """
        Change the tempo.

        :param bpm: New beats per minute
        :type bpm: float
        """
        self.bpm = bpm
        self.beat_interval_ms = 60000.0 / bpm
        self.active_zone_ms = self._calculate_active_zone()

    def get_bpm(self) -> float:
        """
        Return the current tempo.

        :returns: Beats per minute
        :rtype: float
        """
        return self.bpm

    def set_offset(self, offset_ms: float) -> None:
        """
        Set the calibration offset.

        :param offset_ms: Calibration offset in milliseconds
        :type offset_ms: float
        """
        self.offset_ms = offset_ms

    def get_offset(self) -> float:
        """
        Return the current calibration offset.

        :returns: Calibration offset in milliseconds
        :rtype: float
        """
        return self.offset_ms

    def register_resolve_listener(self, callback: Callable[[Beat, bool, bool], None]) -> None:
        """
        Register a callback for when a beat resolves.

        The callback receives (beat, had_successful_click, had_wrong_click).

        :param callback: Function to call when beat resolves
        :type callback: Callable[[Beat, bool, bool], None]
        """
        self.resolve_listeners.append(callback)

    def get_beats(self) -> List[Beat]:
        """
        Return the list of active beats.

        :returns: List of beats
        :rtype: List[Beat]
        """
        return self.beats

    def get_current_beat(self) -> Optional[Beat]:
        """
        Return the beat closest to center (first non-resolved beat).

        :returns: The current beat, or None if no beats active
        :rtype: Optional[Beat]
        """
        for beat in self.beats:
            if beat.state != BeatState.RESOLVED:
                return beat
        return None

    def update(self, dt: float) -> None:
        """
        Advance time and update all beats.

        :param dt: Elapsed time in milliseconds
        :type dt: float
        """
        # Update beat positions
        for beat in self.beats:
            beat.update(dt)

        # Update beat states and resolve passed beats
        self._update_beat_states()

        # Spawn new beats as needed
        self._spawn_beats_if_needed(dt)

        # Remove resolved beats
        self._cleanup_resolved_beats()

    def _update_beat_states(self) -> None:
        """
        Update state for all beats based on their position.
        """
        for beat in self.beats:
            if beat.state == BeatState.RESOLVED:
                continue

            # Adjusted time (apply calibration offset)
            adjusted_time = beat.time_until_center_ms - self.offset_ms

            # Check if beat has passed the late window
            if adjusted_time < -self.late_window_ms:
                # Beat passed without click - resolve as idle
                beat.mark_passed()
                self._fire_resolve_event(beat)
            # Check if beat entered the active zone (where clicks are evaluated)
            elif adjusted_time <= self.active_zone_ms:
                beat.state = BeatState.ACTIVE

    def _spawn_beats_if_needed(self, dt: int) -> None:
        """
        Spawn new beats to maintain lookahead.

        :param dt: Elapsed time in milliseconds
        :type dt: int
        """
        self.time_since_last_spawn_ms += dt

        while self.time_since_last_spawn_ms >= self.beat_interval_ms:
            self.time_since_last_spawn_ms -= self.beat_interval_ms

            # Find the furthest beat's time and spawn one beat later
            if self.beats:
                max_time = max(b.time_until_center_ms for b in self.beats)
                new_time = max_time + self.beat_interval_ms
            else:
                new_time = SPAWN_LOOKAHEAD_MS

            self._spawn_beat(new_time)

    def _cleanup_resolved_beats(self) -> None:
        """
        Remove resolved beats from the list.
        """
        self.beats = [b for b in self.beats if b.state != BeatState.RESOLVED]

    def _fire_resolve_event(self, beat: Beat) -> None:
        """
        Notify listeners that a beat has resolved.

        :param beat: The resolved beat
        :type beat: Beat
        """
        had_successful = beat.was_clicked and beat.click_was_successful
        had_wrong = beat.was_clicked and not beat.click_was_successful

        for listener in self.resolve_listeners:
            listener(beat, had_successful, had_wrong)

    def evaluate_click(self) -> ClickResult:
        """
        Evaluate a click against the current beat.

        :returns: The click timing result
        :rtype: ClickResult
        """
        beat = self.get_current_beat()
        if beat is None:
            return ClickResult.IGNORED

        # If beat is still approaching (not yet in active zone), ignore click
        if beat.state == BeatState.APPROACHING:
            return ClickResult.IGNORED

        # Beat is ACTIVE - evaluate timing
        adjusted_time = beat.time_until_center_ms - self.offset_ms

        # Check if before timing window (early miss)
        if adjusted_time > self.early_window_ms:
            beat.mark_clicked(successful=False)
            self._fire_resolve_event(beat)
            return ClickResult.EARLY

        # Check if after timing window (late miss)
        if adjusted_time < -self.late_window_ms:
            beat.mark_clicked(successful=False)
            self._fire_resolve_event(beat)
            return ClickResult.LATE

        # Within timing window - successful click
        beat.mark_clicked(successful=True)
        self._fire_resolve_event(beat)

        # Determine precision
        if abs(adjusted_time) <= self.perfect_window_ms:
            return ClickResult.PERFECT
        else:
            return ClickResult.GOOD

    def is_in_timing_window(self) -> bool:
        """
        Check if the current beat is in the timing window.

        :returns: True if current beat is in timing window
        :rtype: bool
        """
        beat = self.get_current_beat()
        if beat is None or beat.state != BeatState.ACTIVE:
            return False

        adjusted_time = beat.time_until_center_ms - self.offset_ms
        return -self.late_window_ms <= adjusted_time <= self.early_window_ms

    # Compatibility methods for TempoBar

    def get_beat_phase(self) -> float:
        """
        Return phase of current beat (for backward compatibility).

        Phase 0.0 = beat just spawned, 0.5 = at center, 1.0 = passed.

        :returns: Beat phase
        :rtype: float
        """
        beat = self.get_current_beat()
        if beat is None:
            return 0.5

        # Convert time to phase (0.5 at center)
        phase = 0.5 - (beat.time_until_center_ms / self.beat_interval_ms)
        return max(0.0, min(1.0, phase))

    def get_window_bounds(self) -> tuple:
        """
        Return timing window bounds as phases (for TempoBar).

        :returns: Tuple of (window_start_phase, window_end_phase)
        :rtype: tuple
        """
        # Window phases relative to center (0.5)
        early_phase = self.early_window_ms / self.beat_interval_ms
        late_phase = self.late_window_ms / self.beat_interval_ms
        return (0.5 - early_phase, 0.5 + late_phase)
