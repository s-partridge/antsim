"""
Store actor for BeatClicker.

This module contains the Store Actor, which handles all pricing logic
and purchase transactions for instruments.

Classes:
- Store: Actor managing instrument purchases and pricing
"""

from typing import Dict

from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine import engine


class Store(GameElement):
    """
    Actor managing instrument purchases and pricing logic.

    The Store knows all pricing rules and handles purchase transactions.
    It coordinates with PlayerState for currency and inventory, and uses
    the catalog for instrument definitions.

    :ivar player_state: Reference to player state for currency/inventory
    :vartype player_state: PlayerState
    :ivar catalog: Instrument catalog for definitions
    :vartype catalog: Dict[str, Instrument]
    :ivar broadcaster: Component for publishing purchase events
    :vartype broadcaster: Broadcaster or None
    """

    def __init__(
        self,
        player_state: PlayerState,
        catalog: Dict[str, Instrument],
        name: str | None = None
    ) -> None:
        """
        Initialize the store.

        :param player_state: Player state for currency and inventory
        :type player_state: PlayerState
        :param catalog: Instrument catalog
        :type catalog: Dict[str, Instrument]
        :param name: Human-readable name. Defaults to "Store".
        :type name: str or None
        """
        super().__init__(name)
        self.player_state = player_state
        self.catalog = catalog
        self.broadcaster: Broadcaster | None = None

    def _on_set_up(self) -> None:
        """
        Initialize after registration with the Engine.

        Creates a Broadcaster for publishing purchase events.
        """
        dispatcher = engine.event_dispatcher
        self.broadcaster = Broadcaster(dispatcher)
        self.add_component(self.broadcaster)

    def get_price(self, instrument_id: str) -> int:
        """
        Calculate the current price for an instrument.

        Price scales based on how many are already owned, using the
        instrument's cost_scale parameter from the catalog.

        :param instrument_id: The instrument ID
        :type instrument_id: str
        :returns: Current price in notes
        :rtype: int
        """
        instrument = self.catalog.get(instrument_id)
        if not instrument:
            return 0
        owned = self.player_state.get_owned_count(instrument_id)
        return instrument.get_cost(owned)

    def can_afford(self, instrument_id: str) -> bool:
        """
        Check if the player can afford to purchase an instrument.

        :param instrument_id: The instrument ID
        :type instrument_id: str
        :returns: True if player has enough notes
        :rtype: bool
        """
        price = self.get_price(instrument_id)
        return self.player_state.can_afford(price)

    def purchase(self, instrument_id: str) -> bool:
        """
        Attempt to purchase an instrument.

        Checks affordability, deducts currency, and adds to inventory.
        Transaction is atomic - either fully succeeds or fails with no changes.

        :param instrument_id: The instrument ID to purchase
        :type instrument_id: str
        :returns: True if purchase successful, False if insufficient funds
        :rtype: bool
        """
        if instrument_id not in self.catalog:
            return False

        price = self.get_price(instrument_id)
        if not self.player_state.spend_notes(price):
            return False

        self.player_state.purchase_instrument(instrument_id)

        if self.broadcaster is not None:
            self.broadcaster.publish("notes_changed", notes=self.player_state.notes)
            self.broadcaster.publish("inventory_changed", instrument_id=instrument_id)

        return True

    def get_income_per_beat(self) -> int:
        """
        Calculate total idle income from all owned instruments.

        :returns: Total notes generated per beat
        :rtype: int
        """
        return self.player_state.get_idle_income(self.catalog)
