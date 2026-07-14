"""
Sensor suites: how a creature perceives the world.

A Senses implementation turns world + creature state into the flat
input vector fed to the brain. Different organisms can carry different
sensor suites; the brain's input layer is sized from input_count, so
swapping senses changes genome length.

Classes:
    Senses: ABC for sensor suites
    FoodCompass: Bearing/distance to nearest food, plus energy and bias
    SpeedAwareCompass: FoodCompass plus proprioceptive speed input
    WhiskerSenses: Sector-based food proximity across a forward arc
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from antsim import config

if TYPE_CHECKING:
    from antsim.creature import Creature
    from antsim.world import World


class Senses(ABC):
    """
    Abstract base class for sensor suites.

    Implementations declare how many inputs they produce and compute
    the input vector each tick. The vector length must always equal
    input_count — the brain's input layer is sized from it.

    One instance is shared by every creature of an organism, so
    implementations must be stateless: parameters set in __init__ only,
    no per-creature or per-tick state. Anything a creature must
    remember belongs on the Creature or in a (stateful) Brain.
    """

    @property
    @abstractmethod
    def input_count(self) -> int:
        """Number of floats sense() produces."""

    @abstractmethod
    def sense(self, world: "World", creature: "Creature") -> list[float]:
        """
        Compute the brain's input vector for one creature.

        :param world: The world being sensed
        :type world: World
        :param creature: The creature doing the sensing
        :type creature: Creature
        :returns: Input vector of length input_count
        :rtype: list[float]
        """


class FoodCompass(Senses):
    """
    The original sensor suite: a compass needle to the nearest food.

    Inputs (5): sin and cos of the bearing to the nearest food relative
    to heading, normalized distance, own energy fraction, and a
    constant bias of 1.0.

    Note the compass is omniscient in direction: bearing points at the
    nearest food at any distance, only the distance channel saturates
    at vision_range. A world with no food at all reads as a zero
    bearing vector (a needle pointing nowhere) with the distance
    channel saturated — the same signal shape as "nothing nearby".
    """

    def __init__(self, vision_range: float) -> None:
        """
        Initialize the compass.

        :param vision_range: Distance at which the food-distance input
                             saturates to 1.0
        :type vision_range: float
        """
        self._vision_range = vision_range

    @property
    def input_count(self) -> int:
        return 5

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        target = world.nearest_food(creature)
        if target is None:
            return [
                0.0,
                0.0,
                1.0,
                creature.energy / config.ENERGY_MAX,
                1.0,
            ]

        dx = target.x - creature.x
        dy = target.y - creature.y
        distance = math.hypot(dx, dy)
        rel_angle = math.atan2(dy, dx) - creature.heading
        return [
            math.sin(rel_angle),
            math.cos(rel_angle),
            min(distance / self._vision_range, 1.0),
            creature.energy / config.ENERGY_MAX,
            1.0,
        ]


class SpeedAwareCompass(FoodCompass):
    """
    FoodCompass plus proprioception: the creature feels its own speed.

    Meant to pair with momentum-based motors, where the brain can't
    infer velocity from its own thrust command and needs feedback to
    brake and corner deliberately.

    Inputs (6): the five FoodCompass inputs, then speed normalized by
    the organism's top speed.
    """

    def __init__(self, vision_range: float, max_speed: float) -> None:
        """
        Initialize the compass.

        :param vision_range: Distance at which the food-distance input
                             saturates to 1.0
        :type vision_range: float
        :param max_speed: Normalization constant for the speed input;
                          should match the paired motors' top speed
        :type max_speed: float
        """
        super().__init__(vision_range)
        self._max_speed = max_speed

    @property
    def input_count(self) -> int:
        return 6

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        inputs = super().sense(world, creature)
        inputs.append(min(creature.speed / self._max_speed, 1.0))
        return inputs


class WhiskerSenses(Senses):
    """
    Sector-based food sensing across a forward arc.

    The field of view is split into sector_count equal wedges. Each
    wedge reports the proximity of the strongest food signal inside it:
    1.0 for food at zero distance, fading linearly to 0.0 at
    vision_range. Food outside the arc or beyond vision range is
    invisible — unlike FoodCompass there is no world-spanning needle,
    so searching is a real behavior.

    Unlike a compass this input schema is world-agnostic: wedges could
    carry additional channels (obstacles, other creatures) without
    changing the scheme.

    Inputs (sector_count + 3): one proximity per wedge (leftmost
    first), wall proximity straight ahead, energy fraction, and a
    constant bias of 1.0.

    A world with no food needs no special case here: every wedge simply
    reads 0.0 — silence is the natural zero of this encoding.
    """

    def __init__(
        self, sector_count: int, fov_degrees: float, vision_range: float
    ) -> None:
        """
        Initialize the whiskers.

        :param sector_count: Number of wedges across the field of view
        :type sector_count: int
        :param fov_degrees: Total field of view centered on heading
        :type fov_degrees: float
        :param vision_range: Distance at which signals fade to zero
        :type vision_range: float
        """
        self._sector_count = sector_count
        self._fov = math.radians(fov_degrees)
        self._vision_range = vision_range

    @property
    def input_count(self) -> int:
        return self._sector_count + 3

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        half_fov = self._fov / 2
        sectors = [0.0] * self._sector_count

        for food in world.foods:
            dx = food.x - creature.x
            dy = food.y - creature.y
            distance = math.hypot(dx, dy)
            if distance > self._vision_range:
                continue

            rel_angle = math.atan2(dy, dx) - creature.heading
            rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(rel_angle) > half_fov:
                continue

            index = min(
                int((rel_angle + half_fov) / self._fov * self._sector_count),
                self._sector_count - 1,
            )
            intensity = 1.0 - distance / self._vision_range
            sectors[index] = max(sectors[index], intensity)

        return sectors + [
            self._wall_proximity(world, creature),
            creature.energy / config.ENERGY_MAX,
            1.0,
        ]

    def _wall_proximity(self, world: "World", creature: "Creature") -> float:
        """
        Proximity of the wall straight ahead: 0.0 beyond vision range,
        rising to 1.0 at the wall.

        :param world: The world providing the bounds
        :type world: World
        :param creature: The creature doing the sensing
        :type creature: Creature
        :returns: Wall proximity in 0..1
        :rtype: float
        """
        dir_x = math.cos(creature.heading)
        dir_y = math.sin(creature.heading)

        distance = math.inf
        if dir_x > 1e-9:
            distance = min(distance, (world.width - creature.x) / dir_x)
        elif dir_x < -1e-9:
            distance = min(distance, -creature.x / dir_x)
        if dir_y > 1e-9:
            distance = min(distance, (world.height - creature.y) / dir_y)
        elif dir_y < -1e-9:
            distance = min(distance, -creature.y / dir_y)

        if distance > self._vision_range:
            return 0.0
        return 1.0 - distance / self._vision_range
