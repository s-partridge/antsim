"""Tests for brain architectures and organism genome sizing."""

import pytest

from antsim.brain import MLPBrain, MLPSpec, RNNBrain, RNNSpec
from antsim.evolution import random_genome
from antsim.organism import ORGANISMS


def test_mlp_spec_matches_mlp_brain_length():
    spec = MLPSpec(hidden=(6,))
    assert spec.genome_length(5, 2) == MLPBrain.genome_length((5, 6, 2)) == 50


def test_rnn_genome_length_formula():
    # (in + hidden + 1) * hidden + (hidden + 1) * out
    assert RNNBrain.genome_length(5, 8, 2) == (5 + 8 + 1) * 8 + (8 + 1) * 2 == 130
    assert RNNSpec(hidden=8).genome_length(5, 2) == 130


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
    assert ORGANISMS["ant"].genome_length == 50


def test_every_organism_builds_a_working_brain():
    for organism in ORGANISMS.values():
        genome = random_genome(organism.genome_length)
        brain = organism.build_brain(genome)
        outputs = brain.forward([0.5] * organism.senses.input_count)
        assert len(outputs) == organism.motors.output_count
        assert all(-1.0 <= value <= 1.0 for value in outputs)
