"""
Species definitions: creature archetypes assembled from parts.

A Species bundles a sensor suite, a motor model, a brain topology, and
a mutation strategy into a named, loadable archetype. Genome length
falls out of the combination (senses fix the input layer, motors fix
the output layer), so every species carries its own genome format —
save files are tagged with the species name to keep lineages from
crossing.

Select the active species with config.SPECIES.

Classes:
    Species: Immutable bundle of senses + motors + brain + mutation

Registry:
    SPECIES: Name -> Species mapping of all defined archetypes
"""

from dataclasses import dataclass
from typing import Callable

from antsim.brain import Brain, BrainSpec, MLPSpec, RNNSpec, SetBrainSpec
from antsim.motors import DirectDrive, MomentumDrive, Motors
from antsim.mutation import MutationStrategy, StaticMutation
from antsim.senses import (
    EntitySenses,
    EntityVision,
    FoodCompass,
    Senses,
    SpeedAwareCompass,
    WhiskerSenses,
)


@dataclass(frozen=True)
class Species:
    """
    Immutable creature archetype.

    :ivar name: Registry key; also written into save files
    :ivar senses: Sensor suite (fixes the brain's input shape). Flat
                  suites (Senses) pair with flat brains; set suites
                  (EntitySenses) pair with SetBrainSpec.
    :ivar motors: Motor model (fixes the brain's output layer size)
    :ivar brain: Brain architecture (MLP, RNN, set-pooling, ...)
    :ivar mutation: Zero-argument factory for this species' mutation
                    strategy — the class itself for default tuning, or
                    functools.partial around one to bake in different
                    numbers. A factory, not an instance: strategies are
                    stateful per lineage, so each Population constructs
                    its own. Defaults to StaticMutation.
    """

    name: str
    senses: Senses | EntitySenses
    motors: Motors
    brain: BrainSpec
    mutation: Callable[[], MutationStrategy] = StaticMutation

    @property
    def genome_length(self) -> int:
        """
        Number of floats in this species' brain genome.

        A gene-carrying mutation strategy adds its own genes on top of
        this; Population owns that full layout.
        """
        return self.brain.genome_length(self.senses, self.motors.output_count)

    def build_brain(self, genome: list[float]) -> Brain:
        """
        Construct a fresh brain from a genome.

        :param genome: Flat float genome, length genome_length
        :type genome: list[float]
        :returns: A new brain instance for one creature lifetime
        :rtype: Brain
        """
        return self.brain.build(self.senses, self.motors.output_count, genome)


# The beetle's senses normalize speed by the same top speed its motors
# enforce — defined once so the two can never silently disagree.
_BEETLE_TOP_SPEED = 180.0

SPECIES: dict[str, Species] = {
    # The original creature: direct velocity control and a compass to
    # the nearest food. Topology (5, 6, 2) = 50 genes — identical to
    # the earliest code, so old save files still load.
    "ant": Species(
        name="ant",
        senses=FoodCompass(vision_range=400.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=MLPSpec(hidden=(6,)),
    ),
    # Momentum-based creature: faster top speed but thrust fights drag,
    # so braking for food is a learnable skill. Feels its own speed and
    # loses a little turn authority when moving flat-out.
    "beetle": Species(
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
    "wasp": Species(
        name="wasp",
        senses=WhiskerSenses(sector_count=5, fov_degrees=240.0, vision_range=300.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=MLPSpec(hidden=(8,)),
    ),
    # Recurrent creature: same body and compass as the ant, but eight
    # hidden neurons feed back into themselves each tick — behavior can
    # depend on history, not just the current view.
    "mantis": Species(
        name="mantis",
        senses=FoodCompass(vision_range=400.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=RNNSpec(hidden=8),
    ),
    # Set-pooling creature: perceives every entity in range
    # individually (no nearest, no sectors) and pools them through an
    # evolved shared encoder, so clusters read louder than singletons
    # and what matters about an entity is learned, not designed.
    # Omnidirectional for its first outing; pass fov_degrees to narrow.
    "dragonfly": Species(
        name="dragonfly",
        senses=EntityVision(vision_range=400.0),
        motors=DirectDrive(max_speed=140.0, turn_rate=4.0),
        brain=SetBrainSpec(encoder_out=4, hidden=(6,)),
    ),
}
