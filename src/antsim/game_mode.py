"""
The single AntSim game mode.

AntGameMode creates the World simulation element and a WidgetContext
wrapping the WorldView renderer, and registers both with the mode.

Classes:
    AntGameMode: GameMode running the ant simulation
"""

from beatclicker.engine import engine
from beatclicker.engine.game_mode import GameMode
from beatclicker.engine.widgets.widget import Z_CONTENT
from beatclicker.engine.widgets.widget_context import WidgetContext

from antsim import config
from antsim.controls import TimeControls
from antsim.mutation import MUTATION_STRATEGIES
from antsim.organism import ORGANISMS
from antsim.population import Population
from antsim.world import World
from antsim.world_view import WorldView


class AntGameMode(GameMode):
    """
    GameMode running the ant simulation.

    Assembles the active configuration — a Population for the organism
    selected in config, embodied by a World — and registers three
    top-level elements: the World (simulation), a WidgetContext whose
    root WorldView paints it, and TimeControls for input. The World is
    registered first so it updates before the frame is painted.
    """

    def __init__(self, width: int, height: int) -> None:
        """
        Initialize the mode.

        :param width: World/window width in pixels
        :type width: int
        :param height: World/window height in pixels
        :type height: int
        """
        super().__init__()
        self._width = width
        self._height = height

    def _on_enter(self) -> None:
        """Create and register the world, its rendering context, and controls."""
        mutation = MUTATION_STRATEGIES[config.MUTATION_STRATEGY]()
        population = Population(ORGANISMS[config.ORGANISM], mutation)
        world = World(self._width, self._height, population)
        self.register_element(world)

        view_context = WidgetContext(
            root=WorldView(world, engine.chrono),
            z_index=Z_CONTENT,
            name="WorldViewContext",
        )
        self.register_element(view_context)

        self.register_element(TimeControls(engine.chrono))
