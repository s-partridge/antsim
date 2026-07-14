"""
Rendering for the AntSim world.

WorldView is a display-only widget that reads World state each frame and
paints it: food as green dots, creatures as triangles pointing along
their heading and colored by energy, dead creatures as faint husks, and
a HUD line with generation stats.

Classes:
    WorldView: ReadOnlyView that paints a World
"""

import math

import pygame

from beatclicker.engine.systems.chrono import Chrono
from beatclicker.engine.widgets.readonly_view import ReadOnlyView

from antsim import config
from antsim.creature import Creature
from antsim.world import World

BACKGROUND_COLOR = (20, 24, 28)
FOOD_COLOR = (80, 200, 90)
DEAD_COLOR = (55, 55, 60)
HUD_COLOR = (220, 220, 225)

# Fitness history graph (bottom-left corner)
GRAPH_WIDTH = 260
GRAPH_HEIGHT = 96
GRAPH_MARGIN = 10
GRAPH_PADDING = 6
GRAPH_PANEL_COLOR = (30, 36, 42)
GRAPH_BORDER_COLOR = (70, 78, 86)
GRAPH_BEST_COLOR = (240, 200, 80)
GRAPH_AVG_COLOR = (130, 155, 210)
GRAPH_LABEL_COLOR = (150, 156, 164)
# Downsample very long histories so the polyline stays cheap to draw.
GRAPH_MAX_POINTS = 1000

# Per-frame weight of the FPS exponential moving average — low enough
# that the readout doesn't flicker, high enough to track real changes.
FPS_SMOOTHING = 0.1


class WorldView(ReadOnlyView):
    """
    Display-only widget that paints the entire World.

    Holds a reference to the World and reads its public state at paint
    time (plus the Chrono, for the fast-forward speed readout). Never
    consumes events; its only update logic is presentation state (the
    smoothed FPS readout) — the World itself is a separate GameElement
    that owns all simulation state.
    """

    def __init__(self, world: World, chrono: Chrono) -> None:
        """
        Initialize the view.

        :param world: The world to render
        :type world: World
        :param chrono: The timing system, for the speed readout
        :type chrono: Chrono
        """
        super().__init__(name="WorldView")
        self._world = world
        self._chrono = chrono
        self._font: pygame.font.Font | None = None
        self._font_small: pygame.font.Font | None = None
        self._smoothed_dt = 0.0

    def update(self, dt: float) -> None:
        """
        Track the smoothed frame time for the FPS readout.

        (Widget.update, not the GameElement hook — widgets live in
        their own hierarchy and get a plain update() from their
        WidgetContext.)

        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        if dt <= 0.0:
            return
        if self._smoothed_dt == 0.0:
            self._smoothed_dt = dt
        else:
            self._smoothed_dt += (dt - self._smoothed_dt) * FPS_SMOOTHING

    def paint(self, surface: pygame.Surface) -> None:
        """
        Paint the world: background, food, creatures, then HUD.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        surface.fill(BACKGROUND_COLOR)

        for food in self._world.foods:
            pygame.draw.circle(
                surface, FOOD_COLOR, (int(food.x), int(food.y)), config.FOOD_RADIUS
            )

        for creature in self._world.creatures:
            self._paint_creature(surface, creature)

        self._paint_hud(surface)
        self._paint_history_graph(surface)

    def _paint_creature(self, surface: pygame.Surface, creature: Creature) -> None:
        """
        Paint one creature as a triangle pointing along its heading.

        Color shifts from red (starving) to yellow-green (well fed).
        Dead creatures are drawn as small dark dots.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        :param creature: The creature to paint
        :type creature: Creature
        """
        if not creature.alive:
            pygame.draw.circle(
                surface, DEAD_COLOR, (int(creature.x), int(creature.y)), 3
            )
            return

        energy_frac = max(0.0, min(creature.energy / config.ENERGY_MAX, 1.0))
        color = (
            int(240 - 140 * energy_frac),
            int(80 + 160 * energy_frac),
            70,
        )

        r = config.CREATURE_RADIUS
        h = creature.heading
        # Tip extends past the body radius; base corners sweep back ~143 degrees.
        points = [
            (creature.x + math.cos(h) * r * 1.8,
             creature.y + math.sin(h) * r * 1.8),
            (creature.x + math.cos(h + 2.5) * r,
             creature.y + math.sin(h + 2.5) * r),
            (creature.x + math.cos(h - 2.5) * r,
             creature.y + math.sin(h - 2.5) * r),
        ]
        pygame.draw.polygon(surface, color, points)

    def _paint_hud(self, surface: pygame.Surface) -> None:
        """
        Paint the stats line in the top-left corner.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        if self._font is None:
            self._font = pygame.font.SysFont("consolas", 18)

        world = self._world
        population = world.population
        text = (
            f"{world.species.name}   "
            f"Gen {population.generation}   "
            f"Trial {population.trial}/{population.trials_per_generation}   "
            f"Alive {world.alive_count}/{len(world.creatures)}   "
            f"Time {world.time_remaining:4.1f}s   "
            f"Last best {population.last_best:.0f}   "
            f"Last avg {population.last_avg:.1f}   "
            f"Speed x{self._chrono.time_scale}"
        )
        surface.blit(self._font.render(text, True, HUD_COLOR), (10, 8))

        if self._smoothed_dt > 0.0:
            fps = self._font.render(
                f"{1.0 / self._smoothed_dt:.0f} fps", True, HUD_COLOR
            )
            surface.blit(fps, (surface.get_width() - fps.get_width() - 10, 8))

    def _paint_history_graph(self, surface: pygame.Surface) -> None:
        """
        Paint the per-generation fitness curves in the bottom-left corner.

        Best fitness draws in amber, average in blue-gray, both scaled
        to the all-time best. The panel appears as soon as the first
        generation completes (a single entry draws as dots).

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        population = self._world.population
        history = population.history
        if not history:
            return

        if self._font_small is None:
            self._font_small = pygame.font.SysFont("consolas", 13)

        # Generation range covered, computed before any downsampling.
        gen_start = population.generation - len(history)
        gen_end = population.generation - 1

        # Downsample long histories, always keeping the newest entry.
        if len(history) > GRAPH_MAX_POINTS:
            stride = len(history) // GRAPH_MAX_POINTS + 1
            history = history[::stride] + [history[-1]]

        left = GRAPH_MARGIN
        top = surface.get_height() - GRAPH_MARGIN - GRAPH_HEIGHT
        panel = pygame.Rect(left, top, GRAPH_WIDTH, GRAPH_HEIGHT)
        pygame.draw.rect(surface, GRAPH_PANEL_COLOR, panel)
        pygame.draw.rect(surface, GRAPH_BORDER_COLOR, panel, width=1)

        plot_left = left + GRAPH_PADDING
        plot_top = top + GRAPH_PADDING
        plot_width = GRAPH_WIDTH - 2 * GRAPH_PADDING
        plot_height = GRAPH_HEIGHT - 2 * GRAPH_PADDING

        max_value = max(best for best, _ in history)
        if max_value <= 0:
            max_value = 1.0

        def value_y(entry: tuple[float, float], series_index: int) -> float:
            return (
                plot_top + plot_height
                - min(entry[series_index] / max_value, 1.0) * plot_height
            )

        def polyline(series_index: int) -> list[tuple[float, float]]:
            n = len(history)
            return [
                (plot_left + i / (n - 1) * plot_width, value_y(entry, series_index))
                for i, entry in enumerate(history)
            ]

        # Midline gridline, drawn under the curves.
        mid_y = plot_top + plot_height / 2
        pygame.draw.line(
            surface,
            GRAPH_BORDER_COLOR,
            (plot_left, mid_y),
            (plot_left + plot_width, mid_y),
        )

        if len(history) == 1:
            # A single generation can't make a line — draw dots instead.
            for series_index, color in ((1, GRAPH_AVG_COLOR), (0, GRAPH_BEST_COLOR)):
                y = value_y(history[0], series_index)
                pygame.draw.circle(surface, color, (int(plot_left), int(y)), 2)
        else:
            pygame.draw.lines(surface, GRAPH_AVG_COLOR, False, polyline(1))
            pygame.draw.lines(surface, GRAPH_BEST_COLOR, False, polyline(0))

        title = self._font_small.render(
            f"gen {gen_start}-{gen_end}  best {max_value:.0f}", True, HUD_COLOR
        )
        surface.blit(title, (plot_left, plot_top))

        # Y-scale markers on the right edge: top, midline, and zero.
        for frac, value in ((0.0, max_value), (0.5, max_value / 2), (1.0, 0.0)):
            label = self._font_small.render(f"{value:.0f}", True, GRAPH_LABEL_COLOR)
            surface.blit(
                label,
                (
                    left + GRAPH_WIDTH - GRAPH_PADDING - label.get_width(),
                    plot_top + frac * plot_height - frac * label.get_height(),
                ),
            )
