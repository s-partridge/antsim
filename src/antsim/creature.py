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
    :ivar energy_spent: Total energy drained this trial (passive plus
                        movement)
    :ivar energy_absorbed: Energy actually banked from eating — the
                           part of each meal that fit under ENERGY_MAX.
                           Eating at a full tank absorbs nothing.
    :ivar energy_integral: Time integral of energy over the trial, in
                           energy-seconds; sampled each tick after
                           movement drain. Dead time contributes zero.
    :ivar company_integral: Time integral of summed peer weights under
                            the R/(R+d) kernel (R = NEIGHBOR_RADIUS):
                            a peer weighs 1.0 at contact, 0.5 at
                            distance R, fading toward zero with no
                            cutoff. Dead time contributes zero, and
                            the dead weigh nothing.
    :ivar dispersal_integral: Time integral of the mean complement
                              d/(R+d) across living peers, in [0, 1]
                              per second — 1.0 means maximally spread
                              (and is the no-peers value); near peers
                              dominate the penalty.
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
        self.energy_spent = 0.0
        self.energy_absorbed = 0.0
        self.energy_integral = 0.0
        self.company_integral = 0.0
        self.dispersal_integral = 0.0
