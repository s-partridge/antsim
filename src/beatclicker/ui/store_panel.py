"""
Store panel component for BeatClicker.

This module provides the StorePanel component, which displays
purchasable instruments and handles purchase interactions.

Classes:
- StorePanel: Right-side store interface for purchasing instruments
"""

from typing import Tuple, Callable, List, Dict

import pygame

from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.engine.widgets.widgets import (
    Panel, Label, Button,
    COLOR_PANEL_BG, COLOR_TEXT, COLOR_ACCENT_SECONDARY, COLOR_ACCENT_PRIMARY
)
from beatclicker.engine.widgets.widget import Z_PANEL


# Layout constants
HEADER_HEIGHT = 50
ROW_HEIGHT = 70
ROW_PADDING = 10
BUTTON_WIDTH = 50
BUTTON_HEIGHT = 30

# Colors
COLOR_AFFORDABLE = COLOR_ACCENT_PRIMARY
COLOR_UNAFFORDABLE = (80, 80, 100)


class StorePanel(Panel):
    """
    Store panel displaying purchasable instruments.

    Displays a list of instruments with their names, costs, owned counts,
    and buy buttons. Subscribes to notes_changed and inventory_changed
    events to refresh affordability and owned counts.

    :ivar catalog: Dictionary of instrument definitions
    :vartype catalog: Dict[str, Instrument]
    :ivar player_state: Player state for inventory and currency
    :vartype player_state: PlayerState
    :ivar header_label: The "Store" header label
    :vartype header_label: Label
    :ivar instrument_ids: List of available instrument IDs
    :vartype instrument_ids: List[str]
    :ivar name_labels: Name labels keyed by instrument ID
    :vartype name_labels: Dict[str, Label]
    :ivar info_labels: Info labels (cost/owned) keyed by instrument ID
    :vartype info_labels: Dict[str, Label]
    :ivar buy_buttons: Buy buttons keyed by instrument ID
    :vartype buy_buttons: Dict[str, Button]
    """

    def __init__(self, position: Tuple[int, int],
                 width: int, height: int,
                 catalog: Dict[str, Instrument],
                 player_state: PlayerState,
                 on_purchase: Callable[[str], None],
                 z_index: int = Z_PANEL) -> None:
        """
        Initialize the store panel with instrument catalog and player state.

        :param position: The (x, y) position of the panel
        :type position: Tuple[int, int]
        :param width: The panel width in pixels
        :type width: int
        :param height: The panel height in pixels
        :type height: int
        :param catalog: Dictionary of instrument definitions
        :type catalog: Dict[str, Instrument]
        :param player_state: Player state for inventory and currency
        :type player_state: PlayerState
        :param on_purchase: Callback when purchasing an instrument
        :type on_purchase: Callable[[str], None]
        :param z_index: Render order. Defaults to Z_PANEL.
        :type z_index: int
        """
        super().__init__(
            position=position,
            width=width,
            height=height,
            bg_color=COLOR_PANEL_BG,
            border_color=COLOR_ACCENT_SECONDARY,
            border_width=2,
            z_index=z_index
        )

        # Store references
        self.catalog = catalog
        self.player_state = player_state
        self.on_purchase = on_purchase

        # Create header label
        header_x = position[0] + 20
        header_y = position[1] + 15
        self.header_label = Label(
            position=(header_x, header_y),
            text="Store",
            font_size=32,
            color=COLOR_TEXT
        )
        self.add_child(self.header_label)

        # Create instrument UI elements
        self.instrument_ids: List[str] = list(catalog.keys())
        self.name_labels: Dict[str, Label] = {}
        self.info_labels: Dict[str, Label] = {}
        self.buy_buttons: Dict[str, Button] = {}
        self.purchase_callbacks: Dict[str, Callable[[], None]] = {}

        self._set_up_instrument_rows()

        # Initial refresh
        self._refresh_display()

    def _set_up_instrument_rows(self) -> None:
        """
        Create UI elements for each instrument.
        """
        base_y = self.position[1] + HEADER_HEIGHT

        for i, instrument_id in enumerate(self.instrument_ids):
            row_y = base_y + i * ROW_HEIGHT + ROW_PADDING

            # Name label (includes income info)
            instrument = self.catalog[instrument_id]
            name = instrument.name
            income = instrument.income_per_beat
            name_text = f"{name} (+{income}/beat)"
            name_label = Label(
                position=(self.position[0] + 15, row_y),
                text=name_text,
                font_size=20,
                color=COLOR_TEXT
            )
            self.name_labels[instrument_id] = name_label
            self.add_child(name_label)

            # Info label (cost and owned count)
            info_label = Label(
                position=(self.position[0] + 15, row_y + 22),
                text="",
                font_size=18,
                color=(180, 180, 180)
            )
            self.info_labels[instrument_id] = info_label
            self.add_child(info_label)

            # Buy button
            button_x = self.position[0] + self.width - BUTTON_WIDTH - 15
            button_y = row_y + 5

            # Create purchase callback for this instrument
            purchase_callback = self._create_purchase_callback(instrument_id)
            self.purchase_callbacks[instrument_id] = purchase_callback

            buy_button = Button(
                position=(button_x, button_y),
                width=BUTTON_WIDTH,
                height=BUTTON_HEIGHT,
                text="Buy",
                on_click=purchase_callback,
                font_size=18,
                bg_color=COLOR_AFFORDABLE
            )
            self.buy_buttons[instrument_id] = buy_button
            self.add_child(buy_button)

    def _create_purchase_callback(self,
                                  instrument_id: str) -> Callable[[], None]:
        """
        Create a purchase callback function for a specific instrument.

        :param instrument_id: The instrument ID to purchase
        :type instrument_id: str
        :returns: Callback function that purchases the instrument
        :rtype: Callable[[], None]
        """
        def purchase_callback() -> None:
            cost = self.player_state.get_instrument_cost(
                instrument_id, self.catalog
            )
            if self.player_state.can_afford(cost):
                self.on_purchase(instrument_id)

        return purchase_callback

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a PyGame event, forwarding to children.

        :param event: The PyGame event to process
        :type event: pygame.event.Event
        :returns: True if event was consumed
        :rtype: bool
        """
        # Container handles event routing to children
        return super().handle_event(event)

    def update(self, dt: float) -> None:
        """
        Update the store panel and children.

        Display refresh happens via event handlers instead of polling.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        # Update children only (display refresh happens via events)
        super().update(dt)

    def _refresh_display(self) -> None:
        """
        Refresh displayed information for all instruments.

        Updates cost, owned count, and button affordability colors.
        """
        for instrument_id in self.instrument_ids:
            cost = self.player_state.get_instrument_cost(
                instrument_id, self.catalog
            )
            owned = self.player_state.get_owned_count(instrument_id)
            affordable = self.player_state.can_afford(cost)

            # Update info label
            info_text = f"Cost: {cost}  |  Owned: {owned}"
            self.info_labels[instrument_id].set_text(info_text)

            # Update button color based on affordability
            if affordable:
                self.buy_buttons[instrument_id].bg_color = COLOR_AFFORDABLE
            else:
                self.buy_buttons[instrument_id].bg_color = COLOR_UNAFFORDABLE

