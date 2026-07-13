"""
Beat icon component for BeatClicker.

This module provides the BeatIcon component, the central clickable
element that players interact with to earn notes.

Classes:
- BeatIcon: Clickable circular beat indicator with visual feedback
"""

from typing import Tuple, Callable, Optional

import pygame

from beatclicker.engine.widgets.widget import Widget, Z_CONTENT
from beatclicker.engine.widgets.widgets import COLOR_ACCENT_PRIMARY


# Animation constants
PULSE_DURATION = 0.15  # seconds
PULSE_SCALE_MAX = 1.2


class BeatIcon(Widget):
    """
    Central clickable beat indicator with pulse animation on click.

    Renders a circular icon that responds to clicks with a brief
    pulse animation and invokes a callback.

    :ivar position: The (x, y) center position of the icon
    :vartype position: Tuple[int, int]
    :ivar radius: The base radius of the circle in pixels
    :vartype radius: int
    :ivar on_click: Callback function invoked when icon is clicked
    :vartype on_click: Optional[Callable[[], None]]
    :ivar color: The icon color as RGB tuple
    :vartype color: Tuple[int, int, int]
    :ivar pulse_timer: Remaining pulse animation time in seconds
    :vartype pulse_timer: float
    """

    def __init__(self, position: Tuple[int, int],
                 radius: int = 80,
                 on_click: Optional[Callable[[], None]] = None,
                 color: Tuple[int, int, int] = COLOR_ACCENT_PRIMARY,
                 z_index: int = Z_CONTENT) -> None:
        """
        Initialize the beat icon.

        :param position: The (x, y) center position of the icon
        :type position: Tuple[int, int]
        :param radius: The base radius in pixels. Defaults to 80.
        :type radius: int
        :param on_click: Callback when clicked. Defaults to None.
        :type on_click: Optional[Callable[[], None]]
        :param color: The icon color. Defaults to primary accent.
        :type color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_CONTENT.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.radius = radius
        self.on_click = on_click
        self.color = color
        self.pulse_timer = 0.0

    def _is_point_inside(self, point: Tuple[int, int]) -> bool:
        """
        Check if a point is inside the circular icon.

        :param point: The (x, y) point to test
        :type point: Tuple[int, int]
        :returns: True if the point is inside the circle
        :rtype: bool
        """
        dx = point[0] - self.position[0]
        dy = point[1] - self.position[1]
        distance_squared = dx * dx + dy * dy
        return distance_squared <= self.radius * self.radius

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a PyGame event, detecting clicks on the icon.

        :param event: The PyGame event to process
        :type event: pygame.event.Event
        :returns: True if event was consumed
        :rtype: bool
        """
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and self._is_point_inside(event.pos):
                self.pulse_timer = PULSE_DURATION
                if self.on_click is not None:
                    self.on_click()
                return True
        return False

    def update(self, dt: float) -> None:
        """
        Update the pulse animation timer.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        if self.pulse_timer > 0:
            self.pulse_timer = max(0.0, self.pulse_timer - dt)

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the beat icon with pulse animation.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        # Calculate current scale based on pulse timer
        if self.pulse_timer > 0:
            # Ease out: start at max scale, return to 1.0
            progress = self.pulse_timer / PULSE_DURATION
            scale = 1.0 + (PULSE_SCALE_MAX - 1.0) * progress
        else:
            scale = 1.0

        current_radius = int(self.radius * scale)

        # Draw outer glow when pulsing
        if self.pulse_timer > 0:
            glow_radius = current_radius + 10
            glow_alpha = int(100 * (self.pulse_timer / PULSE_DURATION))
            glow_color = tuple(min(c + 50, 255) for c in self.color)
            pygame.draw.circle(
                surface, glow_color, self.position, glow_radius
            )

        # Draw main circle
        pygame.draw.circle(
            surface, self.color, self.position, current_radius
        )

        # Draw inner highlight
        highlight_radius = int(current_radius * 0.7)
        highlight_color = tuple(min(c + 30, 255) for c in self.color)
        pygame.draw.circle(
            surface, highlight_color, self.position, highlight_radius
        )
