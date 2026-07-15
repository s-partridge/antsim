"""
The AntSim world: space, physics, and tick orchestration.

World is a GameElement owning the spatial simulation. The engine's
fixed-update phase steps it in fixed increments (Chrono schedules the
per-frame step count), and each tick drives every living creature
through the active species' senses -> brain -> motors pipeline, then
handles bounds, energy, and eating itself. Trial and generation
bookkeeping — scoring, breeding, persistence — belongs to the injected
Population; the World only reports fitness to it and spawns whatever
genomes it hands back.

Rendering and input are deliberately absent — WorldView (world_view.py)
reads this object's public state and paints it, and TimeControls
(controls.py) adjusts fast-forward on the engine's Chrono.

Classes:
    World: GameElement owning creatures, food, and the tick loop
"""

import math
import random
from abc import ABC, abstractmethod

from beatclicker.engine.game_element import GameElement

from antsim.food import Food

MAX_SPAWN_FAIL_COUNT = 10

def bound_coord(val: float, lower: float, upper: float) -> float:
    """
    Ensure value is between minimum and maximum
    first by mirroring it across its bound,
    and then clamping it if necessary
    """
    if val < lower:
        val = 2 * lower - val
    elif val > upper:
        val = 2 * upper - val

    return max(lower, min(upper, val))

class FoodSpawner(GameElement, ABC):
    """
    GameElement to control where food spawns within the world
    """
    def __init__(
        self, min_x: int, min_y: int,
        max_x: int, max_y: int, margin: int
    ) -> None:
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y
        self.margin = margin

    def within_bounds(self, x: float, y: float) -> bool:
        """
        Check whether a spawned position is within valid bounds
        """
        if (x > self.min_x + self.margin
            and x < self.max_x - self.margin
            and y > self.min_y + self.margin
            and y < self.max_y - self.margin
            ):
            return True

    @abstractmethod
    def spawn_food(self) -> Food:
        """Create a food pellet and return it"""

    @abstractmethod
    def regenerate(self) -> None:
        """Reset any configuration that subclasses require for a fresh spawn"""

class RandomFoodSpawner(FoodSpawner):
    """
    Spawner that places food at completely random locations within bounds
    """
    def __init__(
        self, min_x: int, min_y: int,
        max_x: int, max_y: int, margin: int
    ) -> None:
        super().__init__(min_x, min_y, max_x, max_y, margin)

    def regenerate(self) -> None:
        pass

    def spawn_food(self) -> Food:
        """Create a food pellet at a random in-bounds position."""
        return Food(
            x=random.uniform(self.min_x + self.margin, self.max_x - self.margin),
            y=random.uniform(self.min_y + self.margin, self.max_y - self.margin),
        )


class ClusteredFoodSpawner(FoodSpawner):
    """
    Spawner that clusters food in gaussian distribution around randomized nuclei
    """
    def __init__(
        self, min_x: int, min_y: int,
        max_x: int, max_y: int, margin: int,
        nucleus_count: int, sigma: float
    ) -> None:
        super().__init__(min_x, min_y, max_x, max_y, margin)
        self.nucleus_count = nucleus_count
        self.sigma = sigma
        self.nuclei = []
        self._set_nuclei()


    def regenerate(self) -> None:
        self.nuclei = []
        self._set_nuclei()


    def _set_nuclei(self):
    
        for n in range(self.nucleus_count):
            # Append random x, y coordinates as a tuple to the list
            self.nuclei.append((
                random.uniform(self.min_x + self.margin, self.max_x - self.margin),
                random.uniform(self.min_y + self.margin, self.max_y - self.margin)
            ))


    def spawn_food(self) -> Food:
        """
        Create a food pellet at random locations based
        on gaussian distribution relative to food nuclei
        """
        nucleus_x, nucleus_y = random.choice(self.nuclei)

        x=random.gauss(nucleus_x, self.sigma)
        y=random.gauss(nucleus_y, self.sigma)

        return Food(
            x=bound_coord(x, self.min_x + self.margin, self.max_x - self.margin),
            y=bound_coord(y, self.min_y + self.margin, self.max_y - self.margin)
        )