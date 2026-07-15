"""
The creature entity.

Classes:
    Creature: One simulated creature with a brain and energy budget
"""

from beatclicker.engine.game_element import GameElement

from antsim import config


class Creature(GameElement):
    """
    One simulated creature.

    Holds position, heading, speed, and energy. A child of World in the
    element tree, but deliberately passive there (updatable=False):
    World drives every creature explicitly each fixed tick through the
    active species' senses -> brain -> motors pipeline, both because
    the world owns space and physics and because scoring depends on the
    genome ordering contract World maintains.

    The creature's brain is not held here. Every creature of a species
    shares one topology and differs only in weights, so the population's
    brains are built as a single stacked BrainBatch (owned by World,
    indexed in genome order) — that is what lets them all think in one
    pass. Conceptually the creature still has a brain; it just doesn't
    hold the object.

    Instance Variables
    ==================

    :ivar genome: The flat float genome this creature's brain was built from
    :ivar x, y: Position in pixels
    :ivar heading: Facing direction in radians
    :ivar speed: Current speed in px/s (persists across ticks for
                 momentum-based motors)
    :ivar energy: Current energy; the creature dies at 0
    :ivar food_eaten: Pellets consumed this trial. Fractional, because
                      a pellet reached by several creatures in the same
                      tick is shared between them (see
                      World._resolve_eating).
    :ivar time_alive: Seconds survived this trial
    :ivar alive: False once energy hits 0
    """

    def __init__(
        self, genome: list[float], x: float, y: float, heading: float
    ) -> None:
        super().__init__(name="Creature", updatable=False)
        self.genome = genome
        self.x = x
        self.y = y
        self.heading = heading
        self.speed = 0.0
        self.energy = config.ENERGY_START
        self.food_eaten = 0.0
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
