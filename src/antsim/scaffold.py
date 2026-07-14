"""
AntSim engine bootstrapper.

AntScaffold wires AntSim into the engine: registers the WindowSystem
and sets AntGameMode as the starting mode. No audio system — AntSim
uses none of BeatClicker's music infrastructure.

Classes:
    AntScaffold: Concrete Scaffold for bootstrapping AntSim
"""

from beatclicker.engine.engine import Engine
from beatclicker.engine.scaffold import Scaffold
from beatclicker.engine.systems.window_system import WindowSystem

from antsim.game_mode import AntGameMode

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "AntSim — Genetic Brains"


class AntScaffold(Scaffold):
    """
    Concrete Scaffold for bootstrapping AntSim into the engine.

    Registers only the WindowSystem, then creates and sets the
    AntGameMode sized to match the window.
    """

    def _initialize_systems(self, engine: Engine) -> None:
        """
        Register the window system.

        :param engine: The engine singleton
        :type engine: Engine
        """
        engine.register_system(
            WindowSystem(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE)
        )

    def _initialize_game(self, engine: Engine) -> None:
        """
        Create and set the starting game mode.

        :param engine: The engine singleton
        :type engine: Engine
        """
        engine.set_mode(AntGameMode(WINDOW_WIDTH, WINDOW_HEIGHT))
