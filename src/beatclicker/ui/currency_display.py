"""
Currency display component for BeatClicker.

This module provides the CurrencyDisplay component which shows the
player's current note count and passive income in the top-left corner.

Classes:
- CurrencyDisplay: Shows note count and income per beat
"""

from typing import Dict, Tuple

import pygame

from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.widgets import Label, COLOR_TEXT
from beatclicker.engine.widgets.widget import Z_OVERLAY


# Subdued color for income display
COLOR_INCOME = (180, 180, 180)


class CurrencyDisplay(Container):
    """
    Display component showing the current note count and passive income.

    Renders "Notes: {count}" on the first line and "(+X/beat)" on the
    second line. Subscribes to notes_changed events to update display.

    :ivar position: The (x, y) position of the display
    :vartype position: Tuple[int, int]
    :ivar notes: Current note count
    :vartype notes: int
    :ivar player_state: Player state for inventory (income calculation only)
    :vartype player_state: PlayerState
    :ivar catalog: Dictionary of instrument definitions for income calculation
    :vartype catalog: Dict[str, Instrument]
    :ivar notes_label: Label displaying note count
    :vartype notes_label: Label
    :ivar income_label: Label displaying income per beat
    :vartype income_label: Label
    """

    def __init__(self, position: Tuple[int, int],
                 player_state: PlayerState,
                 catalog: Dict[str, Instrument],
                 font_size: int = 28,
                 color: Tuple[int, int, int] = COLOR_TEXT,
                 z_index: int = Z_OVERLAY) -> None:
        """
        Initialize the currency display.

        :param position: The (x, y) position of the display
        :type position: Tuple[int, int]
        :param player_state: Player state for currency and inventory
        :type player_state: PlayerState
        :param catalog: Instrument catalog for income calculation
        :type catalog: Dict[str, Instrument]
        :param font_size: The font size in points. Defaults to 28.
        :type font_size: int
        :param color: The text color. Defaults to off-white.
        :type color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_OVERLAY.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.notes = 0
        self.player_state = player_state  # Keep for inventory (income calculation)
        self.catalog = catalog

        # Create notes label
        self.notes_label = Label(
            position=position,
            text="Notes: 0",
            font_size=font_size,
            color=color
        )
        self.add_child(self.notes_label)

        # Create income label below notes label
        income_y = position[1] + font_size + 2
        self.income_label = Label(
            position=(position[0], income_y),
            text="(+0/beat)",
            font_size=font_size - 6,
            color=COLOR_INCOME
        )
        self.add_child(self.income_label)

    def update(self, dt: float) -> None:
        """
        Update the display, refreshing label text from player state.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        # Update income label (still polls inventory for now)
        income = self.player_state.get_idle_income(self.catalog)
        self.income_label.set_text(f"(+{income}/beat)")

        # Update children
        super().update(dt)

    def _on_notes_changed(self, notes: int) -> None:
        """
        Handle notes_changed event.

        Update displayed note count when event is received.

        :param notes: New note count
        :type notes: int
        """
        self.notes = notes
        self.notes_label.set_text(f"Notes: {notes}")
