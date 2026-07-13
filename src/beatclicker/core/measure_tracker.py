"""
Measure, phrase, and beat position tracking for BeatClicker.

This module tracks the hierarchical position of beats within musical
structures: beats within measures, and measures within phrases. This
enables pattern-based composition with harmonic progression and resolution.

Classes:
- TimeSignature: Named tuple representing a time signature
- MeasureTracker: Tracks beat position within measures
- PhraseTracker: Tracks measure position within phrases
"""

from typing import NamedTuple


class TimeSignature(NamedTuple):
    """
    A musical time signature.

    :ivar beats_per_measure: Number of beats in one measure
    :vartype beats_per_measure: int
    :ivar beat_value: Note value that receives one beat (4 = quarter note)
    :vartype beat_value: int
    """

    beats_per_measure: int
    beat_value: int


# Common time signatures
TIME_4_4 = TimeSignature(beats_per_measure=4, beat_value=4)
TIME_3_4 = TimeSignature(beats_per_measure=3, beat_value=4)


class MeasureTracker:
    """
    Track beat position within musical measures.

    Converts beat IDs (sequential integers starting at 0) into
    measure-relative positions, enabling musical patterns that
    vary by beat position.

    :ivar time_signature: The time signature being tracked
    :vartype time_signature: TimeSignature
    """

    def __init__(self, time_signature: TimeSignature = TIME_4_4) -> None:
        """
        Initialize the measure tracker.

        :param time_signature: The time signature to use. Defaults to 4/4.
        :type time_signature: TimeSignature
        """
        self.time_signature = time_signature

    def get_beat_in_measure(self, beat_id: int) -> int:
        """
        Return the 1-indexed beat position within a measure.

        For 4/4 time, returns 1, 2, 3, or 4.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Beat position within measure (1-indexed)
        :rtype: int
        """
        return (beat_id % self.time_signature.beats_per_measure) + 1

    def get_measure_number(self, beat_id: int) -> int:
        """
        Return the 1-indexed measure number for a beat.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Measure number (1-indexed)
        :rtype: int
        """
        return (beat_id // self.time_signature.beats_per_measure) + 1

    def is_downbeat(self, beat_id: int) -> bool:
        """
        Check if this beat is the first beat of a measure (the downbeat).

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is beat 1 of the measure
        :rtype: bool
        """
        return self.get_beat_in_measure(beat_id) == 1

    def is_strong_beat(self, beat_id: int) -> bool:
        """
        Check if this beat is a strong beat in the measure.

        In 4/4 time, beats 1 and 3 are strong.
        In 3/4 time, only beat 1 is strong.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is a strong beat
        :rtype: bool
        """
        beat_pos = self.get_beat_in_measure(beat_id)

        if self.time_signature.beats_per_measure == 4:
            return beat_pos in (1, 3)
        elif self.time_signature.beats_per_measure == 3:
            return beat_pos == 1
        else:
            # Default: only downbeat is strong
            return beat_pos == 1


class PhraseTracker:
    """
    Track measure position within musical phrases.

    A phrase is a group of measures that forms a complete musical thought,
    typically ending with a cadence (resolution). This tracker enables
    chord progressions and phrase-level musical structure.

    :ivar measure_tracker: Underlying measure tracker for beat positioning
    :vartype measure_tracker: MeasureTracker
    :ivar phrase_length: Number of measures in one phrase
    :vartype phrase_length: int
    """

    def __init__(
        self,
        time_signature: TimeSignature = TIME_4_4,
        phrase_length: int = 4
    ) -> None:
        """
        Initialize the phrase tracker.

        :param time_signature: The time signature to use. Defaults to 4/4.
        :type time_signature: TimeSignature
        :param phrase_length: Number of measures per phrase. Defaults to 4.
        :type phrase_length: int
        """
        self.measure_tracker = MeasureTracker(time_signature)
        self.phrase_length = phrase_length

    @property
    def time_signature(self) -> TimeSignature:
        """
        Return the time signature.

        :returns: The time signature
        :rtype: TimeSignature
        """
        return self.measure_tracker.time_signature

    @property
    def beats_per_phrase(self) -> int:
        """
        Return the total number of beats in one phrase.

        :returns: Beats per phrase
        :rtype: int
        """
        return self.phrase_length * self.time_signature.beats_per_measure

    def get_beat_in_measure(self, beat_id: int) -> int:
        """
        Return the 1-indexed beat position within a measure.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Beat position within measure (1-indexed)
        :rtype: int
        """
        return self.measure_tracker.get_beat_in_measure(beat_id)

    def get_measure_number(self, beat_id: int) -> int:
        """
        Return the 1-indexed absolute measure number.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Absolute measure number (1-indexed)
        :rtype: int
        """
        return self.measure_tracker.get_measure_number(beat_id)

    def get_measure_in_phrase(self, beat_id: int) -> int:
        """
        Return the 1-indexed measure position within the current phrase.

        For a 4-measure phrase, returns 1, 2, 3, or 4.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Measure position within phrase (1-indexed)
        :rtype: int
        """
        # Get 0-indexed measure, then mod by phrase length, then 1-index
        absolute_measure_0idx = beat_id // self.time_signature.beats_per_measure
        return (absolute_measure_0idx % self.phrase_length) + 1

    def get_phrase_number(self, beat_id: int) -> int:
        """
        Return the 1-indexed phrase number.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Phrase number (1-indexed)
        :rtype: int
        """
        total_beats_per_phrase = self.beats_per_phrase
        return (beat_id // total_beats_per_phrase) + 1

    def is_downbeat(self, beat_id: int) -> bool:
        """
        Check if this beat is the first beat of a measure.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is beat 1 of the measure
        :rtype: bool
        """
        return self.measure_tracker.is_downbeat(beat_id)

    def is_strong_beat(self, beat_id: int) -> bool:
        """
        Check if this beat is a strong beat in the measure.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is a strong beat
        :rtype: bool
        """
        return self.measure_tracker.is_strong_beat(beat_id)

    def is_phrase_start(self, beat_id: int) -> bool:
        """
        Check if this beat is the first beat of a phrase.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is the first beat of a new phrase
        :rtype: bool
        """
        return (beat_id % self.beats_per_phrase) == 0

    def is_phrase_end(self, beat_id: int) -> bool:
        """
        Check if this beat is the last beat of a phrase.

        This is the resolution point where the melody should return to tonic.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: True if this is the last beat of a phrase
        :rtype: bool
        """
        return ((beat_id + 1) % self.beats_per_phrase) == 0

    def get_beat_in_phrase(self, beat_id: int) -> int:
        """
        Return the 1-indexed beat position within the current phrase.

        For a 4-measure phrase in 4/4 time, returns 1-16.

        :param beat_id: The beat ID (0-indexed sequential counter)
        :type beat_id: int
        :returns: Beat position within phrase (1-indexed)
        :rtype: int
        """
        return (beat_id % self.beats_per_phrase) + 1
