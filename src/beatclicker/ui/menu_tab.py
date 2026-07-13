"""
Menu tab component for BeatClicker.

This module provides the MenuTab component, a hamburger menu button
in the top-right corner that opens a dropdown panel with game options.

Classes:
- MenuTab: Top-right menu button with dropdown panel
"""

from typing import Tuple, Optional, Callable

import pygame

from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.widgets import (
    Button, Panel, Label,
    COLOR_ACCENT_SECONDARY, COLOR_TEXT, COLOR_PANEL_BG
)
from beatclicker.engine.widgets.widget import Z_MENU, Z_DROPDOWN


# Menu panel dimensions
PANEL_WIDTH = 120
PANEL_HEIGHT = 100
BUTTON_HEIGHT = 35
BUTTON_MARGIN = 10


class MenuTab(Container):
    """
    Menu button with dropdown panel containing game options.

    Displays a hamburger icon that toggles a dropdown panel with
    Save and Load buttons.

    NOTE: The "dropdown" is currently an overlay rendered in the center
    of the screen, not a true child widget. This is future work to convert
    to a proper modal dialog pattern.

    :ivar position: The (x, y) position of the button
    :vartype position: Tuple[int, int]
    :ivar width: The button width in pixels
    :vartype width: int
    :ivar height: The button height in pixels
    :vartype height: int
    :ivar bg_color: The button background color
    :vartype bg_color: Tuple[int, int, int]
    :ivar icon_color: The hamburger icon color
    :vartype icon_color: Tuple[int, int, int]
    :ivar hover: Whether the mouse is hovering over the button
    :vartype hover: bool
    :ivar rect: The button rectangle for hit detection
    :vartype rect: pygame.Rect
    :ivar menu_open: Whether the dropdown menu is visible
    :vartype menu_open: bool
    :ivar on_save: Callback for save action
    :vartype on_save: Optional[Callable[[], None]]
    :ivar on_load: Callback for load action
    :vartype on_load: Optional[Callable[[], None]]
    """

    def __init__(self, position: Tuple[int, int],
                 width: int = 40, height: int = 40,
                 bg_color: Tuple[int, int, int] = COLOR_ACCENT_SECONDARY,
                 icon_color: Tuple[int, int, int] = COLOR_TEXT,
                 on_save: Optional[Callable[[], None]] = None,
                 on_load: Optional[Callable[[], None]] = None,
                 z_index: int = Z_MENU) -> None:
        """
        Initialize the menu tab.

        :param position: The (x, y) position of the button
        :type position: Tuple[int, int]
        :param width: The button width in pixels. Defaults to 40.
        :type width: int
        :param height: The button height in pixels. Defaults to 40.
        :type height: int
        :param bg_color: The background color.
        :type bg_color: Tuple[int, int, int]
        :param icon_color: The icon color.
        :type icon_color: Tuple[int, int, int]
        :param on_save: Callback when Save is clicked.
        :type on_save: Optional[Callable[[], None]]
        :param on_load: Callback when Load is clicked.
        :type on_load: Optional[Callable[[], None]]
        :param z_index: Render order. Defaults to Z_MENU.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.width = width
        self.height = height
        self.bg_color = bg_color
        self.icon_color = icon_color
        self.hover = False
        self.rect = pygame.Rect(position[0], position[1], width, height)
        self.menu_open = False
        self.on_save = on_save
        self.on_load = on_load

        # Create dropdown panel and buttons
        self._set_up_dropdown()

    def _set_up_dropdown(self) -> None:
        """
        Create the dropdown panel and its buttons.
        """
        # Panel appears below and to the left of the hamburger button
        panel_x = self.position[0] + self.width - PANEL_WIDTH
        panel_y = self.position[1] + self.height + 5

        self.panel = Panel(
            position=(panel_x, panel_y),
            width=PANEL_WIDTH,
            height=PANEL_HEIGHT,
            bg_color=COLOR_PANEL_BG,
            border_color=COLOR_ACCENT_SECONDARY,
            border_width=2
        )

        self.panel_rect = pygame.Rect(panel_x, panel_y, PANEL_WIDTH, PANEL_HEIGHT)

        # Save button
        button_x = panel_x + BUTTON_MARGIN
        button_y = panel_y + BUTTON_MARGIN
        button_width = PANEL_WIDTH - 2 * BUTTON_MARGIN

        self.save_button = Button(
            position=(button_x, button_y),
            width=button_width,
            height=BUTTON_HEIGHT,
            text="Save",
            on_click=self._handle_save,
            font_size=20
        )

        # Load button
        load_button_y = button_y + BUTTON_HEIGHT + BUTTON_MARGIN
        self.load_button = Button(
            position=(button_x, load_button_y),
            width=button_width,
            height=BUTTON_HEIGHT,
            text="Load",
            on_click=self._handle_load,
            font_size=20
        )

    def _handle_save(self) -> None:
        """
        Handle save button click.
        """
        if self.on_save is not None:
            self.on_save()
        self.menu_open = False

    def _handle_load(self) -> None:
        """
        Handle load button click.
        """
        if self.on_load is not None:
            self.on_load()
        self.menu_open = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a PyGame event, handling menu toggle and button clicks.

        :param event: The PyGame event to process
        :type event: pygame.event.Event
        :returns: True if event was consumed
        :rtype: bool
        """
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
            return False

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            # Check hamburger button click
            if self.rect.collidepoint(event.pos):
                self.menu_open = not self.menu_open
                return True
            # Check if click is outside menu to close it
            elif self.menu_open:
                if not self.panel_rect.collidepoint(event.pos):
                    self.menu_open = False
                    return True

        # Forward events to dropdown buttons when menu is open
        if self.menu_open:
            if self.save_button.handle_event(event):
                return True
            if self.load_button.handle_event(event):
                return True

        return False

    def update(self, dt: float) -> None:
        """
        Update the menu tab.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        # Update children
        super().update(dt)

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the menu tab and dropdown overlay if open.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        # Draw hamburger button background with hover effect
        color = self.bg_color
        if self.hover or self.menu_open:
            color = tuple(min(c + 20, 255) for c in self.bg_color)

        pygame.draw.rect(surface, color, self.rect)

        # Draw hamburger icon (three horizontal lines)
        x, y = self.position
        line_width = 20
        line_height = 3
        line_spacing = 6
        start_x = x + (self.width - line_width) // 2
        start_y = y + (self.height - (3 * line_height + 2 * line_spacing)) // 2

        for i in range(3):
            line_y = start_y + i * (line_height + line_spacing)
            line_rect = pygame.Rect(start_x, line_y, line_width, line_height)
            pygame.draw.rect(surface, self.icon_color, line_rect)

        # Draw dropdown overlay if open (NOTE: This is not a true child widget)
        if self.menu_open:
            self.panel.paint(surface)
            self.save_button.paint(surface)
            self.load_button.paint(surface)
