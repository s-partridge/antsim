"""
Base class for engine infrastructure components.

Systems are reusable building blocks that could work in any game. They handle
infrastructure concerns: window management, audio playback, file I/O, etc.
Systems register with the Engine and respond to lifecycle hooks.

Classes:
    System: ABC for engine systems with lifecycle hooks
"""

from abc import ABC
from typing import Any, final

# Module-level counter for unique system IDs
_next_system_id = 0


def _allocate_system_id() -> int:
    """
    Allocate a unique system ID.

    :returns: The next available system ID
    :rtype: int
    """
    global _next_system_id
    system_id = _next_system_id
    _next_system_id += 1
    return system_id


class System(ABC):
    """
    Abstract base class for engine systems.

    Systems are infrastructure components that provide services to the game.
    Each system has a unique ID assigned at creation and an editable name.
    The Engine calls all lifecycle hooks on all systems unconditionally.

    Template Method Pattern
    =======================

    set_up() and tear_down() are sealed. Override _on_set_up() and
    _on_tear_down() for system-specific initialization and cleanup.
    No super() calls are needed in hook implementations.

    update(), render(), and handle_event() are direct overrides — there
    is no base-class behavior to protect.

    Lifecycle
    =========

    Construction (__init__):
        Store configuration and set up internal state. No side effects,
        no external resources, no interaction with other systems. Other
        systems may not exist yet.

    Initialization (set_up → _on_set_up):
        Acquire resources, connect to hardware, look up other systems.
        All systems are registered by this point. Matches tear_down()
        symmetrically.

    Per-Frame (update, render, handle_event):
        Called each frame for all systems. update() for logic,
        render() for display, handle_event() for input.

    Shutdown (tear_down → _on_tear_down):
        Release resources acquired in _on_set_up(). Called in reverse
        registration order.

    Instance Variables
    ==================

    :ivar system_name: Human-readable name for this system (editable)
    :vartype system_name: str
    :ivar _system_id: Unique identifier assigned at creation (read-only via property)
    :vartype _system_id: int
    """

    def __init__(self, name: str | None = None) -> None:
        """
        Store configuration and set up internal state.

        No side effects, no external resources. Other systems may not
        exist yet. Override to accept configuration parameters.

        :param name: Human-readable name. Defaults to class name.
        :type name: str or None
        """
        self._system_id: int = _allocate_system_id()
        self.system_name: str = name if name is not None else self.__class__.__name__

    @property
    def system_id(self) -> int:
        """
        Unique identifier for this system (read-only).

        :returns: The system's unique ID
        :rtype: int
        """
        return self._system_id

    @final
    def set_up(self) -> None:
        """
        Acquire resources and connect to external services.

        Sealed. Override _on_set_up() for system-specific initialization.
        """
        self._on_set_up()

    def _on_set_up(self) -> None:
        """
        System-specific initialization hook.

        Override to acquire resources, connect to hardware, or look up
        other systems. All systems are registered by the time this runs.
        """
        pass

    def update(self, dt: float) -> None:
        """
        Perform per-frame update logic.

        Override to receive per-frame updates.

        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        pass

    def render(self) -> None:
        """
        Perform per-frame rendering operations.

        Override to participate in the render phase.
        """
        pass

    def handle_event(self, event: Any) -> bool:
        """
        Process an input event.

        Override to receive input events. Return True to consume the event
        and stop propagation.

        :param event: The event to handle (typically a pygame event)
        :type event: Any
        :returns: True if this system consumed the event, False otherwise
        :rtype: bool
        """
        return False

    @final
    def tear_down(self) -> None:
        """
        Release resources acquired in set_up().

        Sealed. Override _on_tear_down() for system-specific cleanup.
        """
        self._on_tear_down()

    def _on_tear_down(self) -> None:
        """
        System-specific teardown hook.

        Override to release resources acquired in _on_set_up(). Called
        in reverse registration order.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self._system_id}, name={self.system_name!r})"
