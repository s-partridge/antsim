"""
Core engine class that runs the main game loop.

The Engine maintains a systems registry and an active GameMode. It
orchestrates the main loop: handle_events → active_mode.update(dt) →
system render hooks. Fully agnostic — makes no assumptions about what
systems or mode are registered.

Classes:
    Engine: Main loop runner with system registry and active GameMode

Entry Point:
    engine: Module-level Engine singleton
"""

import pygame

from beatclicker.engine.system import System
from beatclicker.engine.game_mode import GameMode
from beatclicker.engine.systems.chrono import Chrono
from beatclicker.engine.systems.event_dispatcher import EventDispatcher


class Engine:
    """
    Main game engine that manages systems and the active GameMode.

    The Engine maintains a systems registry keyed by system ID, and holds
    the active GameMode which owns all game elements. It runs the main loop,
    calling all lifecycle hooks on all registered systems unconditionally and
    delegating update/render to the active mode.

    Any game should only ever have one Engine. Use the module-level `engine`
    singleton rather than instantiating this class directly.

    Main Loop Order
    ===============

    1. handle_events: Poll pygame events; distribute to systems then active mode
    2. Fixed-update phase: run Chrono's scheduled sub-steps (zero unless
       fixed stepping is enabled) via active_mode.fixed_update(fixed_dt)
    3. active_mode.update(dt): Update game elements via mode traversal
    4. System render hooks: WindowSystem paints registered contexts and flips

    Instance Variables
    ==================

    :ivar running: Whether the main loop is currently running
    :vartype running: bool
    :ivar _systems: Registry of systems by ID, in registration order
    :vartype _systems: dict[int, System]
    :ivar _active_mode: The currently active game mode
    :vartype _active_mode: GameMode or None
    :ivar chrono: Timing system for delta time and frame limiting
    :vartype chrono: Chrono
    :ivar event_dispatcher: Pub/sub event system for decoupled communication
    :vartype event_dispatcher: EventDispatcher
    """

    def __init__(self) -> None:
        """
        Initialize the engine with empty registries.

        Creates and registers the Chrono timing system and EventDispatcher.
        No resources are acquired — call run() to start.
        """
        self.running: bool = False
        self._systems: dict[int, System] = {}
        self._active_mode: GameMode | None = None

        # Create and register Chrono timing system
        self.chrono = Chrono()
        self.register_system(self.chrono)

        # Create and register EventDispatcher
        self.event_dispatcher = EventDispatcher()
        self.register_system(self.event_dispatcher)

    def register_system(self, system: System) -> None:
        """
        Register a system with the engine.

        Does not call set_up() — that happens when Engine.set_up() is called.

        :param system: The system to register
        :type system: System
        :raises ValueError: If a system with this ID is already registered
        """
        if system.system_id in self._systems:
            raise ValueError(f"System with ID {system.system_id} already registered")
        self._systems[system.system_id] = system

    def set_mode(self, mode: GameMode) -> None:
        """
        Set the active game mode.

        If a mode is currently active, it is exited first. The new mode
        is stored and will be entered when the engine runs (or immediately
        if already running).

        :param mode: The game mode to activate
        :type mode: GameMode
        """
        if self._active_mode is not None:
            self._active_mode.exit()
        self._active_mode = mode

    def set_up(self) -> None:
        """
        Initialize all registered systems.

        Calls set_up() on every system in registration order.
        Called internally by run() before the loop.
        """
        for system in self._systems.values():
            system.set_up()

    def get_system_by_id(self, system_id: int) -> System:
        """
        Retrieve a registered system by its unique ID.

        :param system_id: The unique ID of the system
        :type system_id: int
        :returns: The registered system
        :rtype: System
        :raises KeyError: If no system with that ID is registered
        """
        if system_id not in self._systems:
            raise KeyError(f"No system with ID {system_id} registered")
        return self._systems[system_id]

    def get_system_by_name(self, name: str) -> System:
        """
        Retrieve a registered system by name.

        If multiple systems share the same name, returns the first match.

        :param name: The name of the system
        :type name: str
        :returns: The registered system
        :rtype: System
        :raises KeyError: If no system with that name is registered
        """
        for system in self._systems.values():
            if system.system_name == name:
                return system
        raise KeyError(f"No system with name {name!r} registered")

    def get_systems_by_type(self, system_type: type) -> list[System]:
        """
        Retrieve all registered systems of a given type.

        :param system_type: The type of systems to retrieve
        :type system_type: type
        :returns: List of matching systems (empty if none found)
        :rtype: list[System]
        """
        return [s for s in self._systems.values() if isinstance(s, system_type)]

    def run(self) -> None:
        """
        Start the main game loop.

        Calls set_up() on all systems, then enters the active mode. Runs
        until self.running is set to False (typically via a QUIT event).
        Each iteration calls _handle_events(), _fixed_update(),
        _update(dt), and _render() in sequence. Calls tear_down() after
        the loop exits.
        """
        self.set_up()

        if self._active_mode is not None:
            self._active_mode.enter()

        self.running = True

        while self.running:
            dt = self.chrono.tick(60)
            self._handle_events()
            self._fixed_update()
            self._update(dt)
            self._render()

        self.tear_down()

    def tear_down(self) -> None:
        """
        Release all resources for the active mode and all systems.

        Exits the active game mode first, then tears down all systems
        in reverse registration order.
        """
        if self._active_mode is not None:
            self._active_mode.exit()
            self._active_mode = None

        for system in reversed(list(self._systems.values())):
            system.tear_down()

    def shutdown(self) -> None:
        """Signal the engine to stop the main loop."""
        self.running = False

    def _handle_events(self) -> None:
        """
        Poll and distribute pygame events.

        QUIT events stop the main loop. Other events are passed to all
        systems first, then the active mode. The first handler returning
        True consumes the event.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                continue

            # Distribute to systems first
            consumed = False
            for system in self._systems.values():
                if system.handle_event(event):
                    consumed = True
                    break

            # If not consumed, distribute to the active mode
            if not consumed and self._active_mode is not None:
                self._active_mode.handle_event(event)

    def _fixed_update(self) -> None:
        """
        Run the fixed-timestep phase for the active mode.

        Chrono schedules how many fixed sub-steps this frame runs and
        the simulated duration of each; the active mode cascades every
        sub-step through its element tree. A no-op unless fixed
        stepping has been enabled on Chrono.
        """
        if self._active_mode is None:
            return

        for _ in range(self.chrono.pending_fixed_steps()):
            self._active_mode.fixed_update(self.chrono.fixed_dt)

    def _update(self, dt: float) -> None:
        """
        Run the update phase for all systems and the active mode.

        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        for system in self._systems.values():
            system.update(dt)

        if self._active_mode is not None:
            self._active_mode.update(dt)

    def _render(self) -> None:
        """
        Run the render phase.

        Calls render() on all registered systems. WindowSystem paints all
        registered WidgetContexts in z-order and flips the display.
        """
        for system in self._systems.values():
            system.render()


# Module-level singleton
engine = Engine()
