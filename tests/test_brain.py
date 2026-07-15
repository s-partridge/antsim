"""Tests for brain architectures and species genome sizing."""

from types import SimpleNamespace

import pytest

from antsim.brain import MLPBrain, MLPSpec, RNNBrain, RNNSpec
from antsim.evolution import random_genome
from antsim.senses import EntitySenses
from antsim.species import load_species

SPECIES = load_species()

# Flat brain specs only ask senses for input_count.
FIVE_INPUTS = SimpleNamespace(input_count=5)


def test_mlp_spec_matches_mlp_brain_length():
    spec = MLPSpec(hidden=(6,))
    assert (
        spec.genome_length(FIVE_INPUTS, 2) == MLPBrain.genome_length((5, 6, 2)) == 50
    )


def test_rnn_genome_length_formula():
    # (in + hidden + 1) * hidden + (hidden + 1) * out
    assert RNNBrain.genome_length(5, 8, 2) == (5 + 8 + 1) * 8 + (8 + 1) * 2 == 130
    assert RNNSpec(hidden=8).genome_length(FIVE_INPUTS, 2) == 130


def test_wrong_genome_length_raises():
    with pytest.raises(ValueError):
        MLPBrain((5, 6, 2), [0.0] * 49)
    with pytest.raises(ValueError):
        RNNBrain(5, 8, 2, [0.0] * 129)


def test_rnn_has_memory():
    """The same input produces different output once state has accumulated."""
    genome = [0.3] * RNNBrain.genome_length(3, 4, 2)
    brain = RNNBrain(3, 4, 2, genome)
    inputs = [0.5, -0.2, 1.0]

    first = brain.forward(inputs)
    second = brain.forward(inputs)

    assert first != second


def test_fresh_rnn_brains_are_deterministic():
    """Two fresh brains from the same genome start from identical state."""
    genome = random_genome(RNNBrain.genome_length(3, 4, 2))
    inputs = [0.5, -0.2, 1.0]

    assert RNNBrain(3, 4, 2, genome).forward(inputs) == RNNBrain(
        3, 4, 2, genome
    ).forward(inputs)


def test_mlp_is_stateless():
    """Feedforward brains give identical output for identical input."""
    genome = random_genome(MLPBrain.genome_length((3, 4, 2)))
    brain = MLPBrain((3, 4, 2), genome)
    inputs = [0.5, -0.2, 1.0]

    assert brain.forward(inputs) == brain.forward(inputs)


def test_ant_genome_length_is_stable():
    """Guard the ant's 50-gene format — existing save files depend on it."""
    assert SPECIES["ant"].genome_length == 50


def test_batch_matches_scalar_brains_for_flat_species():
    """A batch is the population's brains — same answers, one call.

    Set-sensing species are covered in test_set_brain.py, where the
    batch takes arrays from the senses rather than the flat vectors a
    scalar brain wants, so the two paths can only be compared end to
    end through a world.
    """
    for species in SPECIES.values():
        if isinstance(species.senses, EntitySenses):
            continue

        genomes = [random_genome(species.genome_length) for _ in range(3)]
        inputs = [[0.5] * species.senses.input_count for _ in genomes]

        batched = species.build_brains(genomes).forward_all(inputs)
        scalar = [
            species.build_brain(genome).forward(creature_inputs)
            for genome, creature_inputs in zip(genomes, inputs)
        ]

        assert len(batched) == len(genomes)
        for batch_row, scalar_row in zip(batched, scalar):
            assert batch_row == pytest.approx(scalar_row, abs=1e-9)


def test_every_species_builds_a_working_brain():
    for species in SPECIES.values():
        genome = random_genome(species.genome_length)
        brain = species.build_brain(genome)
        if isinstance(species.senses, EntitySenses):
            inputs = (
                [[0.0, 1.0, 0.5, 0.3], [0.7, -0.7, 0.2, 0.3]],
                [0.5] * species.senses.extras_count,
            )
        else:
            inputs = [0.5] * species.senses.input_count
        outputs = brain.forward(inputs)
        assert len(outputs) == species.motors.output_count
        assert all(-1.0 <= value <= 1.0 for value in outputs)
