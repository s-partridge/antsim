"""
Concrete widget for holding and managing child widgets.

Container manages a z-sorted list of child widgets. Rendering cascades through
paint() calls; update() and event routing cascade through direct child iteration.
add_child() sets the child's _parent reference for upward event bubbling.

Classes:
    Container: Concrete widget that owns child widgets
"""

from typing import Any

import pygame

from beatclicker.engine.widgets.widget import Widget


class Container(Widget):
    """
    Concrete widget that holds and manages child widgets.

    Maintains children in z-sorted order. Rendering, update, and event
    routing all cascade to children.     Subclasses that add their own visuals
    (backgrounds, borders) should draw them first, then call super().paint().

    Event Routing
    -------------
    Events are routed to enabled children in reverse z-order (highest z-index
    first). The first child to return True consumes the event.

    Instance Variables
    ==================

    :ivar _children: Child widgets sorted by z_index.
    :vartype _children: list[Widget]
    """

    def __init__(self, z_index: int = 0) -> None:
        """
        Initialize the container.

        :param z_index: Render order for this container. Defaults to 0.
        :type z_index: int
        """
        super().__init__(z_index)
        self._children: list[Widget] = []

    def add_child(self, child: Widget) -> None:
        """
        Add a child widget to this container.

        Sets the child's _parent to this container and inserts it into the
        z-sorted child list.

        :param child: The widget to add.
        :type child: Widget
        """
        child._parent = self
        self._children.append(child)
        self._children.sort(key=_get_z_index)

    def remove_child(self, child: Widget) -> None:
        """
        Remove a child widget from this container.

        :param child: The widget to remove.
        :type child: Widget
        """
        if child in self._children:
            self._children.remove(child)

    def update(self, dt: float) -> None:
        """
        Update all children.

        :param dt: Elapsed time since last frame, in seconds.
        :type dt: float
        """
        for child in self._children:
            child.update(dt)

    def paint(self, surface: pygame.Surface) -> None:
        """
        Draw all visible children in z-order.

        Subclasses that need their own visual (background, border, etc.)
        should draw it first, then call super().paint(surface).

        :param surface: The PyGame surface to render to.
        :type surface: pygame.Surface
        """
        for child in self._children:
            if child.visible:
                child.paint(surface)

    def handle_event(self, event: Any) -> bool:
        """
        Route an event to enabled children in reverse z-order.

        :param event: A PyGame event object.
        :type event: pygame.event.Event
        :returns: True if a child consumed the event, False otherwise.
        :rtype: bool
        """
        if not self.enabled:
            return False

        # Iterate in reverse z-order (topmost widget first)
        for child in reversed(self._children):
            if child.enabled and child.handle_event(event):
                return True
        return False


def _get_z_index(widget: Widget) -> int:
    """
    Extract z_index from a widget for sorting.

    :param widget: The widget to get the z_index from.
    :type widget: Widget
    :returns: The widget's z_index.
    :rtype: int
    """
    return widget.z_index
