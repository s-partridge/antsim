"""
Player state for BeatClicker.

This module contains the PlayerState class, which manages all persistent
player data: currency, inventory, and preferences. This is the only
state that gets saved to disk.

Classes:
- PlayerState: Persistent player data (currency, inventory, calibration)
"""

from typing import Any, Dict

from beatclicker.core.instrument import Instrument


class PlayerState:
    """
    Persistent player state that gets saved to disk.

    Contains the player's currency, instrument inventory, and calibration
    preferences. All economy calculations use the catalog for instrument
    definitions.

    :ivar notes: Current note currency
    :vartype notes: int
    :ivar inventory: Owned instrument counts by ID
    :vartype inventory: Dict[str, int]
    :ivar calibration_offset: Audio calibration offset in milliseconds
    :vartype calibration_offset: float
    """

    def __init__(
        self,
        notes: int = 0,
        inventory: Dict[str, int] = None,
        calibration_offset: float = 0.0
    ) -> None:
        """
        Initialize player state.

        :param notes: Starting note count. Defaults to 0.
        :type notes: int
        :param inventory: Initial instrument inventory. Defaults to empty.
        :type inventory: Dict[str, int]
        :param calibration_offset: Calibration offset in ms. Defaults to 0.
        :type calibration_offset: float
        """
        self.notes = notes
        self.inventory: Dict[str, int] = inventory if inventory is not None else {}
        self.calibration_offset = calibration_offset

    def get_owned_count(self, instrument_id: str) -> int:
        """
        Return the number of owned instruments of a given type.

        :param instrument_id: The instrument ID
        :type instrument_id: str
        :returns: Number owned (0 if none)
        :rtype: int
        """
        return self.inventory.get(instrument_id, 0)

    def get_idle_income(self, catalog: Dict[str, Instrument]) -> int:
        """
        Calculate total idle income from all owned instruments.

        :param catalog: Instrument catalog for income lookup
        :type catalog: Dict[str, Instrument]
        :returns: Total notes generated per beat
        :rtype: int
        """
        total = 0
        for instrument_id, count in self.inventory.items():
            instrument = catalog.get(instrument_id)
            if instrument:
                total += instrument.income_per_beat * count
        return total

    def get_instrument_cost(
        self,
        instrument_id: str,
        catalog: Dict[str, Instrument]
    ) -> int:
        """
        Return the current cost to purchase an instrument.

        Cost scales based on how many are already owned, using the
        instrument's cost_scale parameter.

        :param instrument_id: The instrument ID
        :type instrument_id: str
        :param catalog: Instrument catalog for cost lookup
        :type catalog: Dict[str, Instrument]
        :returns: Cost in notes
        :rtype: int
        """
        instrument = catalog.get(instrument_id)
        if not instrument:
            return 0
        owned = self.inventory.get(instrument_id, 0)
        return instrument.get_cost(owned)

    def can_afford(self, amount: int) -> bool:
        """
        Check if the player can afford a given amount.

        :param amount: Amount to check
        :type amount: int
        :returns: True if notes >= amount
        :rtype: bool
        """
        return self.notes >= amount

    def add_notes(self, amount: int, multiplier: float = 1.0) -> int:
        """
        Add notes to the player's total.

        The amount is multiplied by the given multiplier before adding.

        :param amount: Base amount of notes to add
        :type amount: int
        :param multiplier: Multiplier to apply. Defaults to 1.0.
        :type multiplier: float
        :returns: The actual amount added (after multiplier)
        :rtype: int
        """
        earned = int(amount * multiplier)
        self.notes += earned
        return earned

    def spend_notes(self, amount: int) -> bool:
        """
        Attempt to spend notes.

        :param amount: Amount of notes to spend
        :type amount: int
        :returns: True if successful, False if insufficient notes
        :rtype: bool
        """
        if amount > self.notes:
            return False
        self.notes -= amount
        return True

    def purchase_instrument(self, instrument_id: str) -> None:
        """
        Add one instrument to the player's inventory.

        Does not handle currency deduction; caller must use spend_notes.

        :param instrument_id: The instrument ID to purchase
        :type instrument_id: str
        """
        current = self.inventory.get(instrument_id, 0)
        self.inventory[instrument_id] = current + 1

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize player state to a dictionary.

        :returns: Dictionary representation for saving
        :rtype: Dict[str, Any]
        """
        return {
            "notes": self.notes,
            "inventory": dict(self.inventory),
            "calibration_offset": self.calibration_offset
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlayerState":
        """
        Deserialize player state from a dictionary.

        :param data: Dictionary containing player state data
        :type data: Dict[str, Any]
        :returns: New PlayerState instance
        :rtype: PlayerState
        """
        return cls(
            notes=data.get("notes", 0),
            inventory=data.get("inventory", {}),
            calibration_offset=data.get("calibration_offset", 0.0)
        )
