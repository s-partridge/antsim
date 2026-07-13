"""
Concrete widget implementations for UI construction.

This module provides the fundamental building blocks for game UIs:
Label for text display, Panel for containers with backgrounds,
and Button for clickable interactions.

Classes:
    Label: Simple text display widget
    Panel: Container widget with background
    Button: Clickable widget with callback
"""

from typing import Tuple, Callable, Optional

import pygame

from beatclicker.engine.widgets.widget import Widget, Z_CONTENT
from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.readonly_view import ReadOnlyView


# Color palette
COLOR_TEXT = (234, 234, 234)  # #eaeaea - off-white
COLOR_PANEL_BG = (22, 33, 62)  # #16213e - slightly lighter than background
COLOR_ACCENT_PRIMARY = (233, 69, 96)  # #e94560 - vibrant red-pink
COLOR_ACCENT_SECONDARY = (15, 52, 96)  # #0f3460 - blue


class Label(ReadOnlyView):
    """
    Simple text display widget.

    Renders text at a specified position using the default PyGame font.

    :ivar text: The text to display
    :vartype text: str
    :ivar font: The PyGame font used for rendering
    :vartype font: pygame.font.Font
    :ivar color: The text color as RGB tuple
    :vartype color: Tuple[int, int, int]
    :ivar position: The (x, y) position of the label
    :vartype position: Tuple[int, int]
    """

    def __init__(self, position: Tuple[int, int],
                 text: str = "", font_size: int = 24,
                 color: Tuple[int, int, int] = COLOR_TEXT,
                 z_index: int = Z_CONTENT) -> None:
        """
        Initialize the label with text and styling.

        :param position: The (x, y) position of the label
        :type position: Tuple[int, int]
        :param text: The text to display. Defaults to empty string.
        :type text: str
        :param font_size: The font size in points. Defaults to 24.
        :type font_size: int
        :param color: The text color as RGB tuple. Defaults to off-white.
        :type color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_CONTENT.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.text = text
        self.font = pygame.font.Font(None, font_size)
        self.color = color

    def set_text(self, text: str) -> None:
        """
        Update the displayed text.

        :param text: The new text to display
        :type text: str
        """
        self.text = text

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the label text to the surface.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        text_surface = self.font.render(self.text, True, self.color)
        surface.blit(text_surface, self.position)


class Panel(Container):
    """
    Container widget with a solid background.

    Renders a rectangular panel with optional border, then draws children.

    :ivar position: The (x, y) position of the panel
    :vartype position: Tuple[int, int]
    :ivar width: The panel width in pixels
    :vartype width: int
    :ivar height: The panel height in pixels
    :vartype height: int
    :ivar bg_color: The background color as RGB tuple
    :vartype bg_color: Tuple[int, int, int]
    :ivar border_color: The border color as RGB tuple, or None for no border
    :vartype border_color: Optional[Tuple[int, int, int]]
    :ivar border_width: The border width in pixels
    :vartype border_width: int
    :ivar rect: The panel's bounding rectangle
    :vartype rect: pygame.Rect
    """

    def __init__(self, position: Tuple[int, int],
                 width: int, height: int,
                 bg_color: Tuple[int, int, int] = COLOR_PANEL_BG,
                 border_color: Optional[Tuple[int, int, int]] = None,
                 border_width: int = 2,
                 z_index: int = Z_CONTENT) -> None:
        """
        Initialize the panel with dimensions and colors.

        :param position: The (x, y) position of the panel
        :type position: Tuple[int, int]
        :param width: The panel width in pixels
        :type width: int
        :param height: The panel height in pixels
        :type height: int
        :param bg_color: The background color. Defaults to panel background.
        :type bg_color: Tuple[int, int, int]
        :param border_color: The border color, or None for no border.
        :type border_color: Optional[Tuple[int, int, int]]
        :param border_width: The border width in pixels. Defaults to 2.
        :type border_width: int
        :param z_index: Render order. Defaults to Z_CONTENT.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.width = width
        self.height = height
        self.bg_color = bg_color
        self.border_color = border_color
        self.border_width = border_width
        self.rect = pygame.Rect(position[0], position[1], width, height)

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the panel background and border, then draw children.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        pygame.draw.rect(surface, self.bg_color, self.rect)
        if self.border_color is not None:
            pygame.draw.rect(surface, self.border_color, self.rect,
                             self.border_width)
        super().paint(surface)


class Button(Widget):
    """
    Clickable button widget.

    Renders a rectangular button with text and calls a callback when clicked.

    :ivar position: The (x, y) position of the button
    :vartype position: Tuple[int, int]
    :ivar width: The button width in pixels
    :vartype width: int
    :ivar height: The button height in pixels
    :vartype height: int
    :ivar text: The button label text
    :vartype text: str
    :ivar on_click: Callback function invoked when button is clicked
    :vartype on_click: Optional[Callable[[], None]]
    :ivar font: The PyGame font used for the label
    :vartype font: pygame.font.Font
    :ivar bg_color: The background color as RGB tuple
    :vartype bg_color: Tuple[int, int, int]
    :ivar text_color: The text color as RGB tuple
    :vartype text_color: Tuple[int, int, int]
    :ivar hover: Whether the mouse is hovering over the button
    :vartype hover: bool
    :ivar rect: The button's bounding rectangle
    :vartype rect: pygame.Rect
    """

    def __init__(self, position: Tuple[int, int],
                 width: int, height: int, text: str = "",
                 on_click: Optional[Callable[[], None]] = None,
                 font_size: int = 20,
                 bg_color: Tuple[int, int, int] = COLOR_ACCENT_SECONDARY,
                 text_color: Tuple[int, int, int] = COLOR_TEXT,
                 z_index: int = Z_CONTENT) -> None:
        """
        Initialize the button with dimensions, text, and callback.

        :param position: The (x, y) position of the button
        :type position: Tuple[int, int]
        :param width: The button width in pixels
        :type width: int
        :param height: The button height in pixels
        :type height: int
        :param text: The button label text. Defaults to empty string.
        :type text: str
        :param on_click: Callback when clicked. Defaults to None.
        :type on_click: Optional[Callable[[], None]]
        :param font_size: The font size in points. Defaults to 20.
        :type font_size: int
        :param bg_color: The background color. Defaults to secondary accent.
        :type bg_color: Tuple[int, int, int]
        :param text_color: The text color. Defaults to off-white.
        :type text_color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_CONTENT.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.width = width
        self.height = height
        self.text = text
        self.on_click = on_click
        self.font = pygame.font.Font(None, font_size)
        self.bg_color = bg_color
        self.text_color = text_color
        self.hover = False
        self.rect = pygame.Rect(position[0], position[1], width, height)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a PyGame event, detecting clicks on the button.

        :param event: The PyGame event to process
        :type event: pygame.event.Event
        :returns: True if the event was consumed (click on button)
        :rtype: bool
        """
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
            return False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and self.rect.collidepoint(event.pos):
                if self.on_click is not None:
                    self.on_click()
                return True
        return False

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the button to the surface.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        # Draw background with hover effect
        color = self.bg_color
        if self.hover:
            # Lighten the color slightly on hover
            color = tuple(min(c + 20, 255) for c in self.bg_color)

        pygame.draw.rect(surface, color, self.rect)

        # Draw text centered in button
        text_surface = self.font.render(self.text, True, self.text_color)
        text_rect = text_surface.get_rect(center=self.rect.center)
        surface.blit(text_surface, text_rect)
