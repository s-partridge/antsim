"""
The creature entity.

Classes:
    Creature: One simulated creature with a brain and energy budget
"""

from antsim import config
from antsim.brain import Brain


class Creature:
    """
    One simulated creature.

    Holds position, heading, speed, energy, and the brain built from its
    genome. Sensing, thinking, and movement are orchestrated by World
    using the active organism's senses and motors.

    Instance Variables
    ==================

    :ivar genome: The flat float genome this creature's brain was built from
    :ivar brain: The neural network controlling this creature
    :ivar x, y: Position in pixels
    :ivar heading: Facing direction in radians
    :ivar speed: Current speed in px/s (persists across ticks for
                 momentum-based motors)
    :ivar energy: Current energy; the creature dies at 0
    :ivar food_eaten: Pellets consumed this trial
    :ivar time_alive: Seconds survived this trial
    :ivar alive: False once energy hits 0
    """

    def __init__(
        self, genome: list[float], brain: Brain, x: float, y: float, heading: float
    ) -> None:
        self.genome = genome
        self.brain = brain
        self.x = x
        self.y = y
        self.heading = heading
        self.speed = 0.0
        self.energy = config.ENERGY_START
        self.food_eaten = 0
        self.time_alive = 0.0
        self.alive = True

    @property
    def fitness(self) -> float:
        """
        Fitness score for selection.

        Food dominates (100 points each); survival time provides a gentle
        gradient so early random populations still have something to climb.

        :returns: The creature's fitness
        :rtype: float
        """
        return self.food_eaten * 100.0 + self.time_alive
