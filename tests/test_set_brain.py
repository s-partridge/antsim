"""Tests for the set-pooling brain and its spec."""

import random
from types import SimpleNamespace

import pytest

from antsim.brain import MLPBrain, SetBrain, SetBrainSpec
from antsim.evolution import random_genome

# The dragonfly's shape: 4-float tuples, 3 extras, 4 lanes, (6,) core.
TUPLE_WIDTH = 4
EXTRAS_COUNT = 3
ENCODER_OUT = 4
HIDDEN = (6,)
OUTPUTS = 2

ENTITY_SENSES = SimpleNamespace(tuple_width=TUPLE_WIDTH, extras_count=EXTRAS_COUNT)


def _brain(genome=None):
    length = SetBrain.genome_length(
        TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, HIDDEN, OUTPUTS
    )
    if genome is None:
        random.seed(21)
        genome = random_genome(length)
    return SetBrain(TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, HIDDEN, OUTPUTS, genome)


EXTRAS = [0.2, 0.8, 1.0]
ENTITY_A = [0.0, 1.0, 0.6, 0.3]
ENTITY_B = [-0.7, 0.7, 0.2, 0.9]


def test_genome_length_is_encoder_plus_core():
    # Encoder: (width + 1) genes per lane. Core: MLP over pool + extras.
    expected = (TUPLE_WIDTH + 1) * ENCODER_OUT + MLPBrain.genome_length(
        (ENCODER_OUT + EXTRAS_COUNT, *HIDDEN, OUTPUTS)
    )
    assert (
        SetBrain.genome_length(
            TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, HIDDEN, OUTPUTS
        )
        == expected
        == 82
    )
    assert (
        SetBrainSpec(encoder_out=ENCODER_OUT, hidden=HIDDEN).genome_length(
            ENTITY_SENSES, OUTPUTS
        )
        == expected
    )


def test_wrong_genome_length_raises():
    with pytest.raises(ValueError):
        SetBrain(TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, HIDDEN, OUTPUTS, [0.0] * 81)


def test_pooling_is_permutation_invariant():
    """Entity order can never matter — the pool is a sum."""
    brain = _brain()
    forward = brain.forward(([ENTITY_A, ENTITY_B], EXTRAS))
    backward = brain.forward(([ENTITY_B, ENTITY_A], EXTRAS))
    assert forward == backward


def test_empty_entity_set_is_valid_input():
    """No entities pools to the zero vector — silence, not a crash."""
    outputs = _brain().forward(([], EXTRAS))
    assert len(outputs) == OUTPUTS
    assert all(-1.0 <= value <= 1.0 for value in outputs)


def test_entity_count_is_unconstrained():
    """The same brain consumes 1 or 40 entities without any slotting."""
    brain = _brain()
    one = brain.forward(([ENTITY_A], EXTRAS))
    many = brain.forward(([ENTITY_A] * 40, EXTRAS))
    assert len(one) == len(many) == OUTPUTS


def test_clusters_pool_louder_than_singletons():
    """Sum pooling: two identical entities read differently than one."""
    brain = _brain()
    single = brain.forward(([ENTITY_A], EXTRAS))
    cluster = brain.forward(([ENTITY_A, ENTITY_A], EXTRAS))
    assert single != cluster
