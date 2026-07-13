"""
Bootstrapping contract for wiring a game into the engine.

The Scaffold is a temporary object created in main.py that registers systems
with the engine and provides the starting GameMode. After build() completes,
the Scaffold is discarded — the engine never knows it existed.

Classes:
    Scaffold: ABC for game bootstrapping with ordered initialization hooks
"""

from abc import ABC
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from beatclicker.engine.engine import Engine


class Scaffold(ABC):
    """
    Abstract base class for bootstrapping a game into the engine.

    The Scaffold formalizes the contract for wiring game-specific
    configuration into the engine. It is created in main.py, used once
    via build(), and then discarded. The engine never holds a reference
    to it.

    Template Method Pattern
    =======================

    build() is sealed and calls hooks in a guaranteed order:
    _initialize_systems → _initialize_game → _configure_game.

    Systems must exist before the game mode is created, so
    _initialize_systems always runs first. Subclasses override only
    the hooks they need. No super() calls required.

    Hook Responsibilities
    =====================

    :meth:`_initialize_systems`: Register infrastructure systems with the
        engine (WindowSystem, AudioSystem, etc.).

    :meth:`_initialize_game`: Create the starting GameMode and set it on
        the engine via engine.set_mode(). Systems are available here.

    :meth:`_configure_game`: Post-system, post-mode configuration such as
        loading save data or reading external config. Optional.
    """

    @final
    def build(self, engine: "Engine") -> None:
        """
        Bootstrap the engine with game-specific configuration.

        Sealed. Calls initialization hooks in guaranteed order:
        _initialize_systems, _initialize_game, _configure_game.

        :param engine: The engine singleton to configure
        :type engine: Engine
        """
        self._initialize_systems(engine)
        self._initialize_game(engine)
        self._configure_game(engine)

    def _initialize_systems(self, engine: "Engine") -> None:
        """
        Register infrastructure systems with the engine.

        Override to call engine.register_system() for each system the
        game requires (WindowSystem, AudioSystem, etc.).

        :param engine: The engine singleton
        :type engine: Engine
        """
        pass

    def _initialize_game(self, engine: "Engine") -> None:
        """
        Create the starting GameMode and set it on the engine.

        Override to create the initial game mode and call
        engine.set_mode(). All systems registered in _initialize_systems
        are available at this point.

        :param engine: The engine singleton
        :type engine: Engine
        """
        pass

    def _configure_game(self, engine: "Engine") -> None:
        """
        Perform post-system, post-mode configuration.

        Override to load save data, read configuration files, or perform
        any other setup that depends on both systems and the game mode
        being in place. Optional.

        :param engine: The engine singleton
        :type engine: Engine
        """
        pass
