"""Tests for the set-pooling brain and its spec."""

import math
import random
from types import SimpleNamespace

import pytest

from antsim import config
from antsim.brain import MLPBrain, MLPSpec, SetBrain, SetBrainSpec, SetRNNSpec
from antsim.evolution import random_genome
from antsim.food import Food
from antsim.senses import EntityVision

# The dragonfly's shape: 4-float tuples, 3 extras, 4 lanes, (6,) core.
TUPLE_WIDTH = 4
EXTRAS_COUNT = 3
ENCODER_OUT = 4
HIDDEN = (6,)
OUTPUTS = 2
CORE = MLPSpec(HIDDEN)

ENTITY_SENSES = SimpleNamespace(tuple_width=TUPLE_WIDTH, extras_count=EXTRAS_COUNT)


def _brain(genome=None):
    length = SetBrain.genome_length(
        TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, CORE, OUTPUTS
    )
    if genome is None:
        random.seed(21)
        genome = random_genome(length)
    return SetBrain(TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, CORE, OUTPUTS, genome)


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
            TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, CORE, OUTPUTS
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


def test_rnn_core_sizes_from_the_pool():
    """A recurrent core reads the pool plus extras, like any flat brain."""
    from antsim.brain import RNNBrain

    spec = SetRNNSpec(encoder_out=ENCODER_OUT, hidden=8)
    expected = (TUPLE_WIDTH + 1) * ENCODER_OUT + RNNBrain.genome_length(
        ENCODER_OUT + EXTRAS_COUNT, 8, OUTPUTS
    )
    assert spec.genome_length(ENTITY_SENSES, OUTPUTS) == expected


def test_wrong_genome_length_raises():
    with pytest.raises(ValueError):
        SetBrain(TUPLE_WIDTH, EXTRAS_COUNT, ENCODER_OUT, CORE, OUTPUTS, [0.0] * 81)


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


def _scene(food_count, creature_count=6, size=1000.0):
    """A fake world and roster with food both in and out of view."""
    random.seed(4)
    world = SimpleNamespace(
        foods=[
            Food(random.uniform(0, size), random.uniform(0, size))
            for _ in range(food_count)
        ],
        width=size,
        height=size,
    )
    creatures = [
        SimpleNamespace(
            x=random.uniform(0, size),
            y=random.uniform(0, size),
            heading=random.uniform(0, 2 * math.pi),
            energy=random.uniform(1.0, config.ENERGY_MAX),
            speed=0.0,
        )
        for _ in range(creature_count)
    ]
    # The scalar sense() reads the roster off the world, as production
    # code does; sense_all is handed the same list explicitly.
    world.creatures = creatures
    return world, creatures


def _assert_paths_agree(senses, world, creatures, spec=None, ticks=1):
    """The vectorized population path must match per-creature scalars."""
    if spec is None:
        spec = SetBrainSpec(encoder_out=ENCODER_OUT, hidden=HIDDEN)
    genomes = [
        random_genome(spec.genome_length(senses, OUTPUTS)) for _ in creatures
    ]

    batch = spec.build_batch(senses, OUTPUTS, genomes)
    scalars = [spec.build(senses, OUTPUTS, genome) for genome in genomes]

    # Repeat ticks so a stateful core has to keep step, not just agree
    # once from a cold start.
    for _ in range(ticks):
        batched = batch.forward_all(senses.sense_all(world, creatures))
        scalar = [
            brain.forward(senses.sense(world, creature))
            for brain, creature in zip(scalars, creatures)
        ]

        assert len(batched) == len(creatures)
        for batch_row, scalar_row in zip(batched, scalar):
            assert batch_row == pytest.approx(scalar_row, abs=1e-9)


def test_vectorized_path_matches_the_scalar_reference():
    """
    The dense-and-masked population path agrees with filtering
    per creature — the guard on masking after the activation. Zero the
    encoder's inputs instead of its features and every invisible entity
    leaks tanh(bias) into the pool; this test is what catches it.
    """
    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(senses, world, creatures)


def test_vectorized_path_matches_with_a_field_of_view():
    senses = EntityVision(vision_range=300.0, fov_degrees=120.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(senses, world, creatures)


def test_vectorized_path_matches_with_no_food():
    """An empty world pools to silence down both paths."""
    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=0)
    _assert_paths_agree(senses, world, creatures)


def test_vectorized_path_matches_when_nothing_is_in_range():
    """Every entity masked out is the same as an empty world."""
    senses = EntityVision(vision_range=1.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(senses, world, creatures)


def test_speed_channel_adds_one_extra_and_keeps_the_rest_in_place():
    """Proprioception is opt-in: without it, extras are untouched."""
    blind = EntityVision(vision_range=300.0)
    feeling = EntityVision(vision_range=300.0, max_speed=180.0)
    world, creatures = _scene(food_count=5)
    creatures[0].speed = 90.0

    assert blind.extras_count == 3
    assert feeling.extras_count == 4

    _, blind_extras = blind.sense(world, creatures[0])
    _, feeling_extras = feeling.sense(world, creatures[0])

    # Same leading channels, speed inserted, bias still last.
    assert feeling_extras[:2] == blind_extras[:2]
    assert feeling_extras[2] == 0.5
    assert feeling_extras[3] == blind_extras[2] == 1.0


def test_vectorized_path_matches_with_proprioception():
    senses = EntityVision(vision_range=300.0, max_speed=180.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(senses, world, creatures)


def test_vectorized_path_matches_with_a_recurrent_core():
    """Stacked hidden state must advance in step with the scalar brains."""
    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses,
        world,
        creatures,
        spec=SetRNNSpec(encoder_out=ENCODER_OUT, hidden=8),
        ticks=5,
    )
