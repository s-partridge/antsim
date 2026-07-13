"""
Base class for display-only widgets.

ReadOnlyView widgets display information but do not respond to events.
They override handle_event() to always return False, signaling that
they never consume events and do not participate in event routing.

Classes:
    ReadOnlyView: ABC for display-only widgets
"""

from abc import ABC

import pygame

from beatclicker.engine.widgets.widget import Widget


class ReadOnlyView(Widget, ABC):
    """
    Abstract base class for display-only widgets.

    ReadOnlyViews never consume events and have no per-frame update logic
    by default. Subclasses only need to implement paint().

    Override _on_update() if the widget needs animations or time-based behavior.

    Instance Variables
    ==================

    Inherits all instance variables from Widget.
    """

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process an input event. ReadOnlyViews never consume events.

        :param event: The event to handle
        :type event: pygame.event.Event
        :returns: Always False
        :rtype: bool
        """
        return False
