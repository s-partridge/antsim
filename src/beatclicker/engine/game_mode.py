"""
Base class for game scenes that own and drive GameElements.

A GameMode represents a distinct phase of the game — gameplay, main menu,
pause screen, etc. It owns a collection of GameElements and drives their
update/event lifecycle. Switching modes tears down one set of elements
and sets up the next.

Classes:
    GameMode: ABC for game scenes with element management and lifecycle
"""

from abc import ABC
from typing import final

from beatclicker.engine.game_element import GameElement


class GameMode(ABC):
    """
    Abstract base class for game scenes.

    GameMode owns a list of top-level GameElements and drives their update
    and event lifecycle. enter() sets up all elements and calls _on_enter().
    exit() calls _on_exit() and tears down all elements.

    Template Method Pattern
    =======================

    enter() and exit() are sealed. Override _on_enter() to create and
    register elements, and _on_exit() for any pre-teardown cleanup.
    No super() calls are needed in hook implementations.

    Instance Variables
    ==================

    :ivar _elements: Top-level game elements owned by this mode
    :vartype _elements: list[GameElement]
    """

    def __init__(self) -> None:
        """
        Initialize the game mode with an empty element list.
        """
        self._elements: list[GameElement] = []

    def register_element(self, element: GameElement) -> None:
        """
        Register a top-level element with this game mode.

        Call this from _on_enter() to add elements that will participate
        in the update/render/event cycle.

        :param element: The element to register
        :type element: GameElement
        """
        self._elements.append(element)

    @final
    def enter(self) -> None:
        """
        Activate this game mode.

        Sealed. Calls _on_enter() (which should register elements via
        register_element()), then calls set_up() on all registered elements.
        """
        self._on_enter()
        for element in self._elements:
            element.set_up()

    def _on_enter(self) -> None:
        """
        Game mode activation hook.

        Override to create and register game elements via register_element().
        Called before elements are set up.
        """
        pass

    @final
    def exit(self) -> None:
        """
        Deactivate this game mode.

        Sealed. Calls _on_exit() for pre-teardown cleanup, then tears down
        all registered elements in reverse order.
        """
        self._on_exit()
        for element in reversed(self._elements):
            element.tear_down()
        self._elements.clear()

    def _on_exit(self) -> None:
        """
        Game mode deactivation hook.

        Override to perform cleanup before elements are torn down — such as
        saving state or cancelling pending operations.
        """
        pass

    def update(self, dt: float) -> None:
        """
        Update all registered elements.

        Traverses the element list and calls update(dt) on each. The
        active/updatable flags on each element control traversal.

        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        for element in self._elements:
            element.update(dt)

    def fixed_update(self, dt: float) -> None:
        """
        Run one fixed-timestep sub-step on all registered elements.

        Traverses the element list and calls fixed_update(dt) on each.
        Called zero or more times per frame by the engine, as scheduled
        by Chrono.

        :param dt: Simulated time this sub-step advances, in seconds
        :type dt: float
        """
        for element in self._elements:
            element.fixed_update(dt)

    def handle_event(self, event: object) -> bool:
        """
        Distribute an event to registered elements.

        Routes the event through elements in reverse registration order
        (last registered = highest priority). Stops at the first consumer.

        :param event: The event to handle
        :type event: object
        :returns: True if an element consumed the event, False otherwise
        :rtype: bool
        """
        for element in reversed(self._elements):
            if element.handle_event(event):
                return True
        return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(elements={len(self._elements)})"
