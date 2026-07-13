"""
Music theory utilities for BeatClicker.

This module provides musical scale generation and note manipulation
for creating harmonically correct melodic patterns. Scales are defined
as intervals from a root note and can generate MIDI note numbers within
a specified range.

Classes:
- ScaleType: Enum of available musical scale types
- Scale: Musical scale with note generation and membership checking
"""

from enum import Enum, auto
from typing import List


class ScaleType(Enum):
    """
    Enumeration of available musical scale types.

    Each scale type defines a set of intervals (in semitones) from the root.
    """

    MAJOR = auto()
    MINOR = auto()
    PENTATONIC_MAJOR = auto()
    PENTATONIC_MINOR = auto()


# Scale intervals in semitones from root
# These define the pattern of whole and half steps for each scale
SCALE_INTERVALS = {
    ScaleType.MAJOR: [0, 2, 4, 5, 7, 9, 11],
    ScaleType.MINOR: [0, 2, 3, 5, 7, 8, 10],
    ScaleType.PENTATONIC_MAJOR: [0, 2, 4, 7, 9],
    ScaleType.PENTATONIC_MINOR: [0, 3, 5, 7, 10],
}


class Scale:
    """
    A musical scale rooted at a specific MIDI note.

    Generates scale notes within a MIDI range and provides functions
    for accessing scale degrees and checking note membership.

    :ivar root: Root note of the scale (MIDI note number)
    :vartype root: int
    :ivar scale_type: The type of scale
    :vartype scale_type: ScaleType
    :ivar intervals: Intervals in semitones from the root
    :vartype intervals: List[int]
    """

    def __init__(self, root: int = 60, scale_type: ScaleType = ScaleType.MAJOR) -> None:
        """
        Initialize a scale with a root note and type.

        :param root: Root note as MIDI number (60 = middle C). Defaults to 60.
        :type root: int
        :param scale_type: The scale type. Defaults to MAJOR.
        :type scale_type: ScaleType
        """
        self.root = root
        self.scale_type = scale_type
        self.intervals = SCALE_INTERVALS[scale_type]

    def get_notes_in_range(self, low: int, high: int) -> List[int]:
        """
        Return all scale notes within the specified MIDI range.

        :param low: Lowest MIDI note number (inclusive)
        :type low: int
        :param high: Highest MIDI note number (inclusive)
        :type high: int
        :returns: List of MIDI note numbers in ascending order
        :rtype: List[int]
        """
        notes = []

        # Calculate the octave range to cover
        # Start from an octave below low to ensure we catch all notes
        octave_start = (low - self.root) // 12 - 1
        octave_end = (high - self.root) // 12 + 1

        for octave_offset in range(octave_start, octave_end + 1):
            octave_base = self.root + (octave_offset * 12)
            for interval in self.intervals:
                note = octave_base + interval
                if low <= note <= high:
                    notes.append(note)

        return sorted(set(notes))

    def get_degree(self, degree: int, octave_offset: int = 0) -> int:
        """
        Return the MIDI note for a scale degree.

        Scale degrees are 1-indexed (1 = root, 2 = second, etc.).
        Degrees beyond the scale length wrap to the next octave.

        :param degree: Scale degree (1-indexed)
        :type degree: int
        :param octave_offset: Additional octaves to add. Defaults to 0.
        :type octave_offset: int
        :returns: MIDI note number for the specified degree
        :rtype: int
        """
        # Convert 1-indexed degree to 0-indexed
        zero_indexed = degree - 1

        # Handle degrees beyond the scale length
        scale_len = len(self.intervals)
        extra_octaves = zero_indexed // scale_len
        scale_index = zero_indexed % scale_len

        total_octave_offset = octave_offset + extra_octaves
        return self.root + (total_octave_offset * 12) + self.intervals[scale_index]

    def is_in_scale(self, note: int) -> bool:
        """
        Check if a MIDI note is in this scale.

        :param note: MIDI note number to check
        :type note: int
        :returns: True if the note is in the scale
        :rtype: bool
        """
        # Get the pitch class (0-11) relative to root
        pitch_class = (note - self.root) % 12
        return pitch_class in self.intervals

    def get_degree_count(self) -> int:
        """
        Return the number of unique degrees in this scale.

        :returns: Number of scale degrees (7 for major/minor, 5 for pentatonic)
        :rtype: int
        """
        return len(self.intervals)
