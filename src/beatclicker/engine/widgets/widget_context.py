"""
Bridge between the GameElement tree and the Widget hierarchy.

WidgetContext is a GameElement that owns a root Widget subtree. It handles the
lifecycle boundary: set_up/tear_down cascade from the GameElement tree, while
rendering and input cascade through the Widget subtree via draw() and handle_event().

WidgetContext registers with WindowSystem via paint events so WindowSystem can
render all contexts in correct global z-order. The visible flag controls whether
the entire context is drawn.

UI events fire from a Widget, bubble upward through _parent references, and
terminate at WidgetContext.receive_event(), which dispatches via a handler table.

Classes:
    WidgetContext: GameElement that owns and renders a Widget subtree
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import pygame

if TYPE_CHECKING:
    from beatclicker.engine.systems.event_dispatcher import EventDispatcher

from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.widgets.widget import Widget


class WidgetContext(GameElement):
    """
    A GameElement that owns a root Widget subtree and bridges the two hierarchies.

    WidgetContext participates in the GameElement lifecycle (set_up, update,
    tear_down). It registers with WindowSystem via paint events and is painted
    directly by WindowSystem in global z-order.

    UI Events
    ---------
    Widgets call fire_event(), which bubbles upward through _parent references
    until reaching this context. receive_event() dispatches to registered handlers
    via the handler table keyed on (widget, event_name).

    Paint Registration
    ------------------
    On set_up, publishes paint_register to notify WindowSystem. On tear_down,
    publishes paint_unregister. WindowSystem maintains a z-sorted list of
    WidgetContext references and calls paint_context() on each visible context.

    Instance Variables
    ==================

    :ivar z_index: Global render order in the WindowSystem paint list.
    :vartype z_index: int
    :ivar visible: When False, paint_context() is skipped by WindowSystem.
    :vartype visible: bool
    :ivar _root: The root widget of this context's widget subtree.
    :vartype _root: Widget
    :ivar _handlers: Dispatch table mapping (widget, event_name) to handler.
    :vartype _handlers: dict[tuple[Widget, str], Callable]
    :ivar _broadcaster: Component for publishing paint events.
    :vartype _broadcaster: Broadcaster or None
    :ivar _dispatcher: The EventDispatcher, available after set_up().
    :vartype _dispatcher: EventDispatcher or None
    """

    def __init__(
        self,
        root: Widget,
        z_index: int,
        name: str | None = None
    ) -> None:
        """
        Initialize the WidgetContext.

        :param root: The root widget of this context's subtree.
        :type root: Widget
        :param z_index: Global render position in the WindowSystem paint list.
        :type z_index: int
        :param name: Human-readable name for debugging. Defaults to class name.
        :type name: str or None
        """
        super().__init__(name=name, active=True, updatable=True)
        self.z_index: int = z_index
        self.visible: bool = True
        self._root: Widget = root
        self._root._parent = self
        self._handlers: dict[tuple[Widget, str], Callable] = {}
        self._broadcaster: Broadcaster | None = None
        self._dispatcher: EventDispatcher | None = None

    def register_handler(
        self,
        widget: Widget,
        event_name: str,
        handler: Callable
    ) -> None:
        """
        Register a handler for a UI event fired by a specific widget.

        :param widget: The widget whose event to handle.
        :type widget: Widget
        :param event_name: The event name to handle.
        :type event_name: str
        :param handler: The callable to invoke when the event fires.
        :type handler: Callable
        """
        self._handlers[(widget, event_name)] = handler

    def receive_event(self, source: Widget, event_name: str, **params: Any) -> None:
        """
        Dispatch a UI event that has bubbled up from the widget tree.

        Looks up (source, event_name) in the handler table and calls the
        registered handler with the provided keyword arguments. Unregistered
        events are silently ignored.

        :param source: The widget that originally fired the event.
        :type source: Widget
        :param event_name: The name of the UI event.
        :type event_name: str
        :param params: Keyword arguments to pass to the handler.
        """
        handler = self._handlers.get((source, event_name))
        if handler is not None:
            handler(**params)

    def _on_set_up(self) -> None:
        """
        Set up the context: create broadcaster, register with WindowSystem,
        and call _on_context_enter() for subclass initialization.

        Acquires the EventDispatcher from the engine, creates a Broadcaster
        component, and publishes paint_register so WindowSystem adds this
        context to its paint list. After registration, _on_context_enter()
        is called so subclasses can subscribe to events using _dispatcher.
        """
        from beatclicker.engine import engine

        self._dispatcher = engine.get_system_by_name("EventDispatcher")
        self._broadcaster = Broadcaster(self._dispatcher)
        self.add_component(self._broadcaster)
        self._broadcaster.publish(
            "paint_register",
            widget_context=self,
            z_index=self.z_index
        )
        self._on_context_enter()

    def _on_context_enter(self) -> None:
        """
        Subclass initialization hook, called after paint_register is published.

        Override to subscribe to events using _dispatcher, or perform any
        other setup that requires engine systems to be available.
        No super() call needed.
        """

    def _on_context_exit(self) -> None:
        """
        Subclass cleanup hook, called before paint_unregister is published.

        Override for any cleanup needed before the context is removed from
        the WindowSystem paint list. No super() call needed.
        """

    def _on_tear_down(self) -> None:
        """
        Tear down the context: notify WindowSystem to remove from paint list.

        Calls _on_context_exit() for subclass cleanup, then publishes
        paint_unregister. The Broadcaster is still active during both calls.
        """
        self._on_context_exit()
        if self._broadcaster is not None:
            self._broadcaster.publish("paint_unregister", widget_context=self)

    def _on_update(self, dt: float) -> None:
        """
        Delegate update to the root widget.

        :param dt: Elapsed time since last frame, in seconds.
        :type dt: float
        """
        self._root.update(dt)

    def paint_context(self, surface: pygame.Surface) -> None:
        """
        Paint the widget subtree to the surface.

        Called by WindowSystem each frame for each visible registered context.
        Skipped entirely if visible is False.

        :param surface: The PyGame surface to paint to.
        :type surface: pygame.Surface
        """
        if self.visible:
            self._root.paint(surface)

    def _on_handle_event(self, event: Any) -> bool:
        """
        Delegate input event handling to the root widget.

        :param event: A PyGame event object.
        :type event: pygame.event.Event
        :returns: True if the event was consumed, False otherwise.
        :rtype: bool
        """
        return self._root.handle_event(event)
