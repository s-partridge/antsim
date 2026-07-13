"""
MIDI instrument configuration for audio synthesis.

This module defines the MidiInstrument class, which contains all MIDI-related
configuration for an instrument sound. This is engine-level configuration
that AudioSystem uses to play notes.

Classes:
    MidiInstrument: MIDI configuration for an instrument sound
"""

from typing import Any, Dict


class MidiInstrument:
    """
    MIDI configuration for an instrument sound.

    Contains all parameters needed by AudioSystem to play notes for this
    instrument. This is engine-level data with no game-specific fields
    like cost or income.

    Core MIDI Settings
    ==================

    :ivar id: Unique identifier for registration and lookup
    :vartype id: str
    :ivar midi_program: General MIDI program number (0-127)
    :vartype midi_program: int
    :ivar midi_channel: MIDI channel (0-15, channel 9 reserved for percussion)
    :vartype midi_channel: int
    :ivar default_note: Default MIDI note number (60 = middle C)
    :vartype default_note: int
    :ivar is_percussion: Whether this instrument uses drum channel semantics
    :vartype is_percussion: bool

    Modulation Settings
    ===================

    :ivar velocity: Default note velocity (0-127)
    :vartype velocity: int
    :ivar attack: Attack time in milliseconds
    :vartype attack: int
    :ivar release: Release time in milliseconds
    :vartype release: int
    :ivar cutoff: Filter cutoff frequency (0-127, where 127 is fully open)
    :vartype cutoff: int
    """

    def __init__(
        self,
        id: str,
        midi_program: int,
        midi_channel: int,
        default_note: int,
        is_percussion: bool = False,
        velocity: int = 100,
        attack: int = 10,
        release: int = 100,
        cutoff: int = 127
    ) -> None:
        """
        Initialize a MIDI instrument configuration.

        :param id: Unique identifier for registration and lookup
        :type id: str
        :param midi_program: General MIDI program number (0-127)
        :type midi_program: int
        :param midi_channel: MIDI channel (0-15, channel 9 for percussion)
        :type midi_channel: int
        :param default_note: Default MIDI note number (60 = middle C)
        :type default_note: int
        :param is_percussion: Whether this uses drum channel semantics. Defaults to False.
        :type is_percussion: bool
        :param velocity: Default note velocity (0-127). Defaults to 100.
        :type velocity: int
        :param attack: Attack time in milliseconds. Defaults to 10.
        :type attack: int
        :param release: Release time in milliseconds. Defaults to 100.
        :type release: int
        :param cutoff: Filter cutoff frequency (0-127). Defaults to 127 (fully open).
        :type cutoff: int
        """
        self.id = id
        self.midi_program = midi_program
        self.midi_channel = midi_channel
        self.default_note = default_note
        self.is_percussion = is_percussion
        self.velocity = velocity
        self.attack = attack
        self.release = release
        self.cutoff = cutoff

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MidiInstrument":
        """
        Construct a MidiInstrument from a dictionary.

        Extracts MIDI-related fields from a dictionary, typically a subset
        of instrument configuration loaded from JSON.

        :param data: Dictionary containing MIDI properties
        :type data: Dict[str, Any]
        :returns: New MidiInstrument instance
        :rtype: MidiInstrument
        :raises KeyError: If a required key is missing
        """
        return cls(
            id=data["id"],
            midi_program=data["midi_program"],
            midi_channel=data["midi_channel"],
            default_note=data["default_note"],
            is_percussion=data.get("is_percussion", False),
            velocity=data.get("velocity", 100),
            attack=data.get("attack", 10),
            release=data.get("release", 100),
            cutoff=data.get("cutoff", 127)
        )

    def __repr__(self) -> str:
        return (
            f"MidiInstrument(id={self.id!r}, program={self.midi_program}, "
            f"channel={self.midi_channel}, note={self.default_note})"
        )
