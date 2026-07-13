"""
Chain display component for BeatClicker.

This module provides the ChainDisplay component which shows the
player's current chain count and multiplier.

Classes:
- ChainDisplay: Shows chain count and multiplier
"""

from typing import Tuple

import pygame

from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.widgets import Label, COLOR_TEXT, COLOR_ACCENT_PRIMARY
from beatclicker.engine.widgets.widget import Z_OVERLAY


class ChainDisplay(Container):
    """
    Display component showing the current chain count and multiplier.

    Renders the chain count prominently with the multiplier below it.
    The display pulses or highlights when chain is active.

    Subscribes to chain_changed events to update display.

    :ivar position: The (x, y) center position of the display
    :vartype position: Tuple[int, int]
    :ivar chain: Current chain count
    :vartype chain: int
    :ivar multiplier: Current multiplier value
    :vartype multiplier: float
    :ivar color: The text color
    :vartype color: Tuple[int, int, int]
    :ivar accent_color: Color for active chain highlight
    :vartype accent_color: Tuple[int, int, int]
    :ivar chain_label: Label displaying chain count
    :vartype chain_label: Label
    :ivar mult_label: Label displaying multiplier
    :vartype mult_label: Label
    """

    def __init__(self, position: Tuple[int, int],
                 color: Tuple[int, int, int] = COLOR_TEXT,
                 accent_color: Tuple[int, int, int] = COLOR_ACCENT_PRIMARY,
                 z_index: int = Z_OVERLAY) -> None:
        """
        Initialize the chain display.

        :param position: The (x, y) center position of the display
        :type position: Tuple[int, int]
        :param color: The text color. Defaults to off-white.
        :type color: Tuple[int, int, int]
        :param accent_color: Color when chain is active. Defaults to primary accent.
        :type accent_color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_OVERLAY.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.chain = 0
        self.multiplier = 1.0
        self.color = color
        self.accent_color = accent_color

        # Create chain label (centered at position)
        self.chain_label = Label(
            position=position,  # Will be re-centered in update()
            text="Chain: 0",
            font_size=48,
            color=color
        )
        self.add_child(self.chain_label)

        # Create multiplier label (centered below chain)
        mult_y = position[1] + 30
        self.mult_label = Label(
            position=(position[0], mult_y),  # Will be re-centered in update()
            text="x1.0",
            font_size=24,
            color=accent_color
        )
        self.mult_label.visible = False  # Hidden by default
        self.add_child(self.mult_label)

    def update(self, dt: float) -> None:
        """
        Update the display, refreshing label text and colors from state.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        # Update chain label text and color
        chain_text = f"Chain: {self.chain}"
        self.chain_label.set_text(chain_text)

        if self.chain > 0:
            self.chain_label.color = self.accent_color
        else:
            self.chain_label.color = self.color

        # Center chain label based on text width
        text_surface = self.chain_label.font.render(chain_text, True, self.chain_label.color)
        text_width = text_surface.get_width()
        centered_x = self.position[0] - text_width // 2
        self.chain_label.position = (centered_x, self.position[1] - text_surface.get_height() // 2)

        # Update multiplier label
        if self.chain > 0:
            mult_text = f"x{self.multiplier:.1f}"
            self.mult_label.set_text(mult_text)
            self.mult_label.color = self.accent_color
            self.mult_label.visible = True

            # Center multiplier label
            mult_surface = self.mult_label.font.render(mult_text, True, self.mult_label.color)
            mult_width = mult_surface.get_width()
            mult_x = self.position[0] - mult_width // 2
            mult_y = self.position[1] + 30
            self.mult_label.position = (mult_x, mult_y)
        else:
            self.mult_label.visible = False

        # Update children
        super().update(dt)

    def _on_chain_changed(self, chain: int, multiplier: float) -> None:
        """
        Handle chain_changed event.

        Update stored chain and multiplier values when event is received.

        :param chain: New chain count
        :type chain: int
        :param multiplier: New multiplier value
        :type multiplier: float
        """
        self.chain = chain
        self.multiplier = multiplier
