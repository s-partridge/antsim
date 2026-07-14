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
from antsim.persistence import LineageStore
from antsim.population import Population
from antsim.species import load_species
from antsim.world import World
from antsim.world_view import WorldView


class AntGameMode(GameMode):
    """
    GameMode running the ant simulation.

    The composition root: the one place config is read and turned into
    constructed objects — a Population for the species selected in
    config, embodied by a World. Registers three top-level elements:
    the World (simulation), a WidgetContext whose root WorldView paints
    it, and TimeControls for input. The World is registered first so it
    updates before the frame is painted.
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
        store = LineageStore(
            save_dir=config.SAVE_DIR,
            log_dir=config.FITNESS_LOG_DIR,
            save_enabled=config.SAVE_ENABLED,
            log_enabled=config.FITNESS_LOG_ENABLED,
        )
        species_registry = load_species(config.SPECIES_FILE)
        if config.SPECIES not in species_registry:
            raise ValueError(
                f"config.SPECIES {config.SPECIES!r} is not defined in "
                f"{config.SPECIES_FILE}; available: "
                f"{', '.join(sorted(species_registry))}"
            )
        population = Population(
            species_registry[config.SPECIES],
            store,
            size=config.CREATURE_COUNT,
            trials_per_generation=config.TRIALS_PER_GENERATION,
            elite_count=config.ELITE_COUNT,
            tournament_k=config.TOURNAMENT_K,
        )
        world = World(
            self._width,
            self._height,
            population,
            food_count=config.FOOD_COUNT,
            generation_seconds=config.GENERATION_SECONDS,
        )
        self.register_element(world)

        view_context = WidgetContext(
            root=WorldView(world, engine.chrono),
            z_index=Z_CONTENT,
            name="WorldViewContext",
        )
        self.register_element(view_context)

        self.register_element(TimeControls(engine.chrono))
