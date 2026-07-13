"""
Base class for the widget hierarchy.

Widgets are visual UI elements that exist in a parallel hierarchy to GameElements.
They are owned and managed by WidgetContext objects, which bridge the two worlds.
Widgets handle rendering, input, and UI event propagation — they do not participate
in the GameElement lifecycle directly.

UI events are propagated upward through _parent references via fire_event(). Each
widget in the chain forwards unhandled events to its parent until the WidgetContext
at the root receives and dispatches them.

Classes:
    Widget: ABC for all UI elements
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import pygame

if TYPE_CHECKING:
    from beatclicker.engine.widgets.widget_context import WidgetContext


# Z-index constants for widget layering
Z_BACKGROUND = 0
Z_CONTENT = 10
Z_OVERLAY = 20
Z_PANEL = 30
Z_MENU = 40
Z_DROPDOWN = 50
Z_MODAL = 100


class Widget(ABC):
    """
    Abstract base class for all UI elements.

    Widgets form their own hierarchy, separate from the GameElement tree. Each
    widget knows its parent (another Widget or the owning WidgetContext) and can
    propagate UI events upward via fire_event().

    Rendering is driven by paint(), which subclasses implement. Container subclasses
    are responsible for cascading paint() calls to their children.

    Instance Variables
    ==================

    :ivar z_index: Render order within parent container (higher = on top).
    :vartype z_index: int
    :ivar visible: When False, paint() is skipped.
    :vartype visible: bool
    :ivar enabled: When False, event handling is skipped.
    :vartype enabled: bool
    :ivar _parent: The owning parent widget or WidgetContext.
    :vartype _parent: Widget or WidgetContext or None
    """

    def __init__(
        self,
        z_index: int = Z_CONTENT,
        name: str | None = None
    ) -> None:
        """
        Initialize the widget.

        :param z_index: Render order within parent (higher = on top). Defaults to Z_CONTENT.
        :type z_index: int
        :param name: Human-readable name for debugging. Defaults to class name.
        :type name: str or None
        """
        self.z_index: int = z_index
        self.visible: bool = True
        self.enabled: bool = True
        self.element_name: str = name if name is not None else self.__class__.__name__
        self._parent: Widget | WidgetContext | None = None

    def update(self, dt: float) -> None:
        """
        Update widget state.

        Default implementation is a no-op. Override for animations or time-driven
        state changes.

        :param dt: Elapsed time since last frame, in seconds.
        :type dt: float
        """

    @abstractmethod
    def paint(self, surface: pygame.Surface) -> None:
        """
        Render this widget to the surface.

        Implement to draw this widget's visual content. Container subclasses must
        also call paint() on their children to propagate rendering down the tree.

        :param surface: The PyGame surface to render to.
        :type surface: pygame.Surface
        """
        ...

    def handle_event(self, event: Any) -> bool:
        """
        Handle an input event.

        Default implementation returns False (event not consumed). Override in
        interactive widgets to process input.

        :param event: A PyGame event object.
        :type event: pygame.event.Event
        :returns: True if the event was consumed, False otherwise.
        :rtype: bool
        """
        return False

    def fire_event(self, event_name: str, **params: Any) -> None:
        """
        Fire a UI event and propagate it upward to the parent.

        The event bubbles up through the widget hierarchy until it reaches
        the owning WidgetContext, which dispatches it via its handler table.

        :param event_name: The name of the UI event to fire.
        :type event_name: str
        :param params: Keyword arguments passed to the event handler.
        """
        if self._parent is not None:
            self._parent.receive_event(self, event_name, **params)

    def receive_event(self, source: Widget, event_name: str, **params: Any) -> None:
        """
        Receive a UI event bubbling up from a child widget and forward it upward.

        Default implementation propagates the event to this widget's own parent.
        WidgetContext overrides this to dispatch via its handler table.

        :param source: The widget that originally fired the event.
        :type source: Widget
        :param event_name: The name of the UI event.
        :type event_name: str
        :param params: Keyword arguments associated with the event.
        """
        if self._parent is not None:
            self._parent.receive_event(source, event_name, **params)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.element_name!r}, z={self.z_index})"
