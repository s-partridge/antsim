"""
Beat object for BeatClicker.

This module provides the Beat class representing an individual beat
that travels along the timeline.

Classes:
- Beat: An individual beat with position and state
- BeatState: Enum representing beat lifecycle states
"""

from enum import Enum, auto


class BeatState(Enum):
    """
    Lifecycle state of a beat.

    :cvar APPROACHING: Beat is far away, clicks are ignored (safe to click)
    :cvar ACTIVE: Beat is in evaluation zone, clicks have consequences
    :cvar RESOLVED: Beat has been clicked or passed, awaiting removal
    """

    APPROACHING = auto()
    ACTIVE = auto()
    RESOLVED = auto()


class Beat:
    """
    An individual beat traveling along the timeline.

    Each beat has a position (time offset from "now"), a state, and
    tracks whether it was successfully clicked.

    :ivar beat_id: Unique identifier for this beat
    :vartype beat_id: int
    :ivar time_until_center_ms: Time in ms until this beat reaches center
    :vartype time_until_center_ms: float
    :ivar state: Current lifecycle state
    :vartype state: BeatState
    :ivar was_clicked: Whether player clicked during this beat's window
    :vartype was_clicked: bool
    :ivar click_was_successful: Whether the click was in the timing window
    :vartype click_was_successful: bool
    """

    def __init__(self, beat_id: int, time_until_center_ms: float) -> None:
        """
        Initialize a new beat.

        :param beat_id: Unique identifier for this beat
        :type beat_id: int
        :param time_until_center_ms: Time until beat reaches center
        :type time_until_center_ms: float
        """
        self.beat_id = beat_id
        self.time_until_center_ms = time_until_center_ms
        self.state = BeatState.APPROACHING
        self.was_clicked = False
        self.click_was_successful = False

    def update(self, dt: float) -> None:
        """
        Advance the beat's position by the elapsed time.

        :param dt: Elapsed time in milliseconds
        :type dt: float
        """
        self.time_until_center_ms -= dt

    def mark_clicked(self, successful: bool) -> None:
        """
        Mark this beat as clicked.

        :param successful: Whether the click was in the timing window
        :type successful: bool
        """
        self.was_clicked = True
        self.click_was_successful = successful
        self.state = BeatState.RESOLVED

    def mark_passed(self) -> None:
        """
        Mark this beat as passed (no click, idle production).
        """
        self.state = BeatState.RESOLVED
