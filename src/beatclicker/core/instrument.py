"""
Instrument definition for BeatClicker.

This module defines the Instrument class, which represents a purchasable
instrument in the game's store. It contains identity and economy data,
plus a reference to the MidiInstrument for audio configuration.

Classes:
    Instrument: Purchasable instrument with economy stats and MIDI reference
"""

from typing import Any, Dict

from beatclicker.engine.systems.midi_instrument import MidiInstrument


# Default cost scaling: cost doubles every 3 purchases
DEFAULT_COST_SCALE = 3


class Instrument:
    """
    Purchasable instrument in the game's store.

    Contains identity and economy configuration for an instrument that can
    be purchased and generates income. The MIDI audio configuration is
    delegated to a MidiInstrument member.

    Identity
    ========

    :ivar id: Unique identifier used for saves and lookups
    :vartype id: str
    :ivar name: Display name shown in the UI
    :vartype name: str

    Economy
    =======

    :ivar base_cost: Starting purchase price in notes
    :vartype base_cost: int
    :ivar cost_scale: Number of purchases for cost to double
    :vartype cost_scale: float
    :ivar income_per_beat: Notes earned per beat when owned
    :vartype income_per_beat: int

    Audio
    =====

    :ivar midi: MIDI configuration for audio playback
    :vartype midi: MidiInstrument
    """

    def __init__(
        self,
        id: str,
        name: str,
        base_cost: int,
        income_per_beat: int,
        midi: MidiInstrument,
        cost_scale: float = DEFAULT_COST_SCALE
    ) -> None:
        """
        Initialize a purchasable instrument.

        :param id: Unique identifier used for saves and lookups
        :type id: str
        :param name: Display name shown in the UI
        :type name: str
        :param base_cost: Starting purchase price in notes
        :type base_cost: int
        :param income_per_beat: Notes earned per beat when owned
        :type income_per_beat: int
        :param midi: MIDI configuration for audio playback
        :type midi: MidiInstrument
        :param cost_scale: Number of purchases for cost to double. Defaults to DEFAULT_COST_SCALE.
        :type cost_scale: float
        """
        self.id = id
        self.name = name
        self.base_cost = base_cost
        self.cost_scale = cost_scale
        self.income_per_beat = income_per_beat
        self.midi = midi

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Instrument":
        """
        Construct an Instrument from a dictionary.

        Create an Instrument instance from a dictionary, typically loaded
        from JSON configuration. Extracts economy fields and creates the
        MidiInstrument from the same data.

        :param data: Dictionary containing instrument properties
        :type data: Dict[str, Any]
        :returns: New Instrument instance
        :rtype: Instrument
        :raises KeyError: If a required key is missing
        """
        midi = MidiInstrument.from_dict(data)
        return cls(
            id=data["id"],
            name=data["name"],
            base_cost=data["base_cost"],
            income_per_beat=data["income_per_beat"],
            midi=midi,
            cost_scale=data.get("cost_scale", DEFAULT_COST_SCALE)
        )

    def get_cost(self, owned_count: int) -> int:
        """
        Calculate the purchase cost based on how many are already owned.

        :param owned_count: Number of this instrument currently owned
        :type owned_count: int
        :returns: Cost in notes for the next purchase
        :rtype: int
        """
        return round(self.base_cost * (2 ** (owned_count / self.cost_scale)))

    def __repr__(self) -> str:
        return f"Instrument(id={self.id!r}, name={self.name!r}, midi={self.midi!r})"
