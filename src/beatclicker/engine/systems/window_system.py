"""
PyGame window management system.

WindowSystem creates and owns the PyGame display surface. It subscribes to
paint_register, paint_unregister, and paint_reorder events to maintain a
z-sorted list of WidgetContext objects. Each frame, render() draws all
visible contexts in z-order and flips the display.

Classes:
    WindowSystem: System managing PyGame window and display
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pygame

from beatclicker.engine.system import System

if TYPE_CHECKING:
    from beatclicker.engine.systems.event_dispatcher import EventDispatcher
    from beatclicker.engine.widgets.widget_context import WidgetContext


class WindowSystem(System):
    """
    System managing PyGame window and display.

    Creates and owns the PyGame display surface. On set_up, subscribes to
    paint events from the EventDispatcher so WidgetContexts can self-register.
    Each frame, render() draws all visible contexts in global z-order and
    flips the display.

    Instance Variables
    ==================

    :ivar _width: Window width in pixels.
    :vartype _width: int
    :ivar _height: Window height in pixels.
    :vartype _height: int
    :ivar _title: Window title string.
    :vartype _title: str
    :ivar _surface: PyGame display surface, None before set_up().
    :vartype _surface: pygame.Surface or None
    :ivar _paint_list: Z-sorted list of registered WidgetContexts.
    :vartype _paint_list: list[WidgetContext]
    :ivar _dispatcher: The EventDispatcher used for paint event subscriptions.
    :vartype _dispatcher: EventDispatcher or None
    :ivar _sub_register: Subscription ID for paint_register.
    :vartype _sub_register: int or None
    :ivar _sub_unregister: Subscription ID for paint_unregister.
    :vartype _sub_unregister: int or None
    :ivar _sub_reorder: Subscription ID for paint_reorder.
    :vartype _sub_reorder: int or None
    """

    def __init__(
        self, width: int, height: int, title: str, name: str | None = None
    ) -> None:
        """
        Initialize the window system.

        :param width: Window width in pixels.
        :type width: int
        :param height: Window height in pixels.
        :type height: int
        :param title: Window title.
        :type title: str
        :param name: Human-readable name. Defaults to "WindowSystem".
        :type name: str or None
        """
        super().__init__(name)
        self._width: int = width
        self._height: int = height
        self._title: str = title
        self._surface: pygame.Surface | None = None
        self._paint_list: list[WidgetContext] = []
        self._dispatcher: EventDispatcher | None = None
        self._sub_register: int | None = None
        self._sub_unregister: int | None = None
        self._sub_reorder: int | None = None

    @property
    def surface(self) -> pygame.Surface:
        """
        Get the display surface.

        :returns: The PyGame display surface.
        :rtype: pygame.Surface
        :raises RuntimeError: If called before set_up().
        """
        if self._surface is None:
            raise RuntimeError("WindowSystem not initialized; call set_up() first")
        return self._surface

    @property
    def width(self) -> int:
        """
        Get the window width.

        :returns: Window width in pixels.
        :rtype: int
        """
        return self._width

    @property
    def height(self) -> int:
        """
        Get the window height.

        :returns: Window height in pixels.
        :rtype: int
        """
        return self._height

    def _on_set_up(self) -> None:
        """
        Initialize PyGame display and subscribe to paint events.

        Subscribes to paint_register, paint_unregister, and paint_reorder
        channels so WidgetContexts can self-register via the EventDispatcher.
        """
        from beatclicker.engine import engine

        pygame.display.set_caption(self._title)
        self._surface = pygame.display.set_mode((self._width, self._height))

        self._dispatcher = engine.get_system_by_name("EventDispatcher")
        self._sub_register = self._dispatcher.subscribe(
            "paint_register", self._on_paint_register
        )
        self._sub_unregister = self._dispatcher.subscribe(
            "paint_unregister", self._on_paint_unregister
        )
        self._sub_reorder = self._dispatcher.subscribe(
            "paint_reorder", self._on_paint_reorder
        )

    def flip(self) -> None:
        """
        Flip the display buffer to show the current frame.
        """
        pygame.display.flip()

    def render(self) -> None:
        """
        Paint all visible WidgetContexts in z-order and flip the display.

        Iterates the paint list from lowest to highest z_index, calling
        paint_context() on each visible context. Flips the display when done.
        """
        surface = self.surface
        for ctx in self._paint_list:
            ctx.paint_context(surface)
        pygame.display.flip()

    def handle_event(self, event: Any) -> bool:
        """
        Handle window-level events.

        Handles ESC key to quit by posting a QUIT event.

        :param event: A PyGame event object.
        :type event: pygame.event.Event
        :returns: True if the event was consumed.
        :rtype: bool
        """
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            return True
        return False

    def _on_tear_down(self) -> None:
        """
        Unsubscribe from paint events and clean up PyGame display.
        """
        if self._dispatcher is not None:
            if self._sub_register is not None:
                self._dispatcher.unsubscribe("paint_register", self._sub_register)
            if self._sub_unregister is not None:
                self._dispatcher.unsubscribe("paint_unregister", self._sub_unregister)
            if self._sub_reorder is not None:
                self._dispatcher.unsubscribe("paint_reorder", self._sub_reorder)

        self._paint_list.clear()
        self._surface = None
        pygame.display.quit()

    def _on_paint_register(self, widget_context: WidgetContext, z_index: int) -> None:
        """
        Register a WidgetContext in the paint list.

        :param widget_context: The context to register.
        :type widget_context: WidgetContext
        :param z_index: The render order for this context.
        :type z_index: int
        """
        self._paint_list.append(widget_context)
        self._paint_list.sort(key=_get_z_index)

    def _on_paint_unregister(self, widget_context: WidgetContext) -> None:
        """
        Remove a WidgetContext from the paint list.

        :param widget_context: The context to remove.
        :type widget_context: WidgetContext
        """
        if widget_context in self._paint_list:
            self._paint_list.remove(widget_context)

    def _on_paint_reorder(self, widget_context: WidgetContext, z_index: int) -> None:
        """
        Update a WidgetContext's z_index and re-sort the paint list.

        :param widget_context: The context to reorder.
        :type widget_context: WidgetContext
        :param z_index: The new render order.
        :type z_index: int
        """
        widget_context.z_index = z_index
        self._paint_list.sort(key=_get_z_index)


def _get_z_index(ctx: WidgetContext) -> int:
    """
    Extract z_index from a WidgetContext for sorting.

    :param ctx: The WidgetContext to get the z_index from.
    :type ctx: WidgetContext
    :returns: The context's z_index.
    :rtype: int
    """
    return ctx.z_index
