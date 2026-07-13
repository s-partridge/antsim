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

from beatclicker.engine.widgets.readonly_view import ReadOnlyView

from antsim import config
from antsim.world import Creature, World

BACKGROUND_COLOR = (20, 24, 28)
FOOD_COLOR = (80, 200, 90)
DEAD_COLOR = (55, 55, 60)
HUD_COLOR = (220, 220, 225)


class WorldView(ReadOnlyView):
    """
    Display-only widget that paints the entire World.

    Holds a reference to the World and reads its public state at paint
    time. Never consumes events and has no update logic — the World
    itself is a separate GameElement that owns all simulation state.
    """

    def __init__(self, world: World) -> None:
        """
        Initialize the view.

        :param world: The world to render
        :type world: World
        """
        super().__init__(name="WorldView")
        self._world = world
        self._font: pygame.font.Font | None = None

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
        text = (
            f"{world.organism.name}   "
            f"Gen {world.generation}   "
            f"Alive {world.alive_count}/{len(world.creatures)}   "
            f"Time {world.time_remaining:4.1f}s   "
            f"Last best {world.last_best:.0f}   "
            f"Last avg {world.last_avg:.1f}   "
            f"Speed x{world.time_scale}"
        )
        surface.blit(self._font.render(text, True, HUD_COLOR), (10, 8))
