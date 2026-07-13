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
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from antsim import config

if TYPE_CHECKING:
    from antsim.world import Creature, World


class Senses(ABC):
    """
    Abstract base class for sensor suites.

    Implementations declare how many inputs they produce and compute
    the input vector each tick. The vector length must always equal
    input_count — the brain's input layer is sized from it.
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
