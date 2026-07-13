"""
BeatClicker engine bootstrapper.

BCScaffold wires BeatClicker-specific configuration into the engine:
registers infrastructure systems and sets the starting game mode.
It is created once in main.py, used via build(), and then discarded.

Classes:
    BCScaffold: Concrete Scaffold for bootstrapping BeatClicker
"""

from typing import Dict

from beatclicker.core.bc_audio_system import BCAudioSystem
from beatclicker.core.bc_game_mode import BCGameMode
from beatclicker.core.catalog import load_catalog
from beatclicker.core.instrument import Instrument
from beatclicker.engine.scaffold import Scaffold
from beatclicker.engine.systems.window_system import WindowSystem
from beatclicker.engine.engine import Engine


# Window configuration
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "BeatClicker"


class BCScaffold(Scaffold):
    """
    Concrete Scaffold for bootstrapping BeatClicker into the engine.

    Registers the WindowSystem and BCAudioSystem, then creates and sets
    the initial BCGameMode. The catalog is loaded once here and shared
    with both the audio system and the game mode. The engine never knows
    this object exists.
    """

    def _initialize_systems(self, engine: Engine) -> None:
        """
        Register BeatClicker infrastructure systems with the engine.

        Loads the instrument catalog, registers it with the audio system,
        and stores it for use when creating the game mode.

        :param engine: The engine singleton
        :type engine: Engine
        """
        window_system = WindowSystem(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE)
        engine.register_system(window_system)

        self._catalog: Dict[str, Instrument] = load_catalog()
        audio_system = BCAudioSystem(self._catalog)
        engine.register_system(audio_system)

    def _initialize_game(self, engine: Engine) -> None:
        """
        Create and set the starting game mode.

        :param engine: The engine singleton
        :type engine: Engine
        """
        engine.set_mode(BCGameMode(self._catalog))
