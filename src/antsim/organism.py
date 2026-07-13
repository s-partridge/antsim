"""
Organism definitions: creature archetypes assembled from parts.

An Organism bundles a sensor suite, a motor model, and a brain
topology into a named, loadable archetype. Genome length falls out of
the combination (senses fix the input layer, motors fix the output
layer), so every organism carries its own genome format — save files
are tagged with the organism name to keep lineages from crossing.

Select the active organism with config.ORGANISM.

Classes:
    Organism: Immutable bundle of senses + motors + brain topology

Registry:
    ORGANISMS: Name -> Organism mapping of all defined archetypes
"""

from dataclasses import dataclass

from antsim.brain import Brain, BrainSpec, MLPSpec, RNNSpec
from antsim.motors import DirectDrive, MomentumDrive, Motors
from antsim.senses import FoodCompass, Senses, SpeedAwareCompass, WhiskerSenses


@dataclass(frozen=True)
class Organism:
    """
    Immutable creature archetype.

    :ivar name: Registry key; also written into save files
    :ivar senses: Sensor suite (fixes the brain's input layer size)
    :ivar motors: Motor model (fixes the brain's output layer size)
    :ivar brain: Brain architecture (MLP, RNN, ...)
    """

    name: str
    senses: Senses
    motors: Motors
    brain: BrainSpec

    @property
    def genome_length(self) -> int:
        """Number of floats in this organism's genome."""
        return self.brain.genome_length(
            self.senses.input_count, self.motors.output_count
        )

    def build_brain(self, genome: list[float]) -> Brain:
        """
        Construct a fresh brain from a genome.

        :param genome: Flat float genome, length genome_length
        :type genome: list[float]
        :returns: A new brain instance for one creature lifetime
        :rtype: Brain
        """
        return self.brain.build(
            self.senses.input_count, self.motors.output_count, genome
        )


# The beetle's senses normalize speed by the same top speed its motors
# enforce — defined once so the two can never silently disagree.
_BEETLE_TOP_SPEED = 180.0

ORGANISMS: dict[str, Organism] = {
    # The original creature: direct velocity control and a compass to
    # the nearest food. Topology (5, 6, 2) = 50 genes — identical to
    # the pre-organism code, so old save files still load.
    "ant": Organism(
        name="ant",
        senses=FoodCompass(vision_range=400.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=MLPSpec(hidden=(6,)),
    ),
    # Momentum-based creature: faster top speed but thrust fights drag,
    # so braking for food is a learnable skill. Feels its own speed and
    # loses a little turn authority when moving flat-out.
    "beetle": Organism(
        name="beetle",
        senses=SpeedAwareCompass(vision_range=400.0, max_speed=_BEETLE_TOP_SPEED),
        motors=MomentumDrive(
            max_speed=_BEETLE_TOP_SPEED,
            accel=540.0,
            drag=3.0,
            turn_rate=4.0,
            speed_turn_penalty=0.35,
        ),
        brain=MLPSpec(hidden=(8,)),
    ),
    # Whisker creature: no world-spanning compass — food is only
    # visible within a forward arc and limited range, so searching is
    # a behavior that must evolve rather than a given. Also feels the
    # wall straight ahead.
    "wasp": Organism(
        name="wasp",
        senses=WhiskerSenses(sector_count=5, fov_degrees=240.0, vision_range=300.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=MLPSpec(hidden=(8,)),
    ),
    # Recurrent creature: same body and compass as the ant, but eight
    # hidden neurons feed back into themselves each tick — behavior can
    # depend on history, not just the current view.
    "mantis": Organism(
        name="mantis",
        senses=FoodCompass(vision_range=400.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=RNNSpec(hidden=8),
    ),
}
