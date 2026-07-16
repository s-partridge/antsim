"""Tests for the whisker retina and the whisker convolution brain."""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from antsim.brain import (
    ConvBrainSpec,
    ConvRNNSpec,
    MLPBrain,
    WhiskerConvBrain,
    whisker_retina,
    whisker_retina_all,
)
from antsim.evolution import random_genome

WHISKERS = 8
ENTITY_SENSES = SimpleNamespace(tuple_width=4, extras_count=3)
OUTPUTS = 2


def _entity(bearing, proximity=1.0, kind=0.5):
    return [math.sin(bearing), math.cos(bearing), proximity, kind]


# --- retina ----------------------------------------------------------


def test_retina_conserves_deposited_mass():
    """Wherever bearings fall, total mass is proximity summed."""
    random.seed(13)
    entities = [
        _entity(random.uniform(-math.pi, math.pi), random.uniform(0.1, 1.0))
        for _ in range(30)
    ]
    retina = whisker_retina(entities, WHISKERS)
    total = sum(row[0] for row in retina)
    expected = sum(entity[2] for entity in entities)
    assert total == pytest.approx(expected, abs=1e-9)


def test_entity_at_a_whisker_center_deposits_into_one_cell():
    """Whisker k's center bearing is -pi + (k + 0.5) * 2pi / S."""
    center = -math.pi + 2.5 * (2 * math.pi / WHISKERS)
    retina = whisker_retina([_entity(center, proximity=0.8)], WHISKERS)
    assert retina[2][0] == pytest.approx(0.8, abs=1e-9)
    assert sum(row[0] for row in retina) == pytest.approx(0.8, abs=1e-9)


def test_entity_between_whiskers_splits_across_both():
    """On a boundary, the deposit lands half-and-half in the neighbors."""
    boundary = -math.pi + 3 * (2 * math.pi / WHISKERS)
    retina = whisker_retina([_entity(boundary, proximity=1.0)], WHISKERS)
    assert retina[2][0] == pytest.approx(0.5, abs=1e-9)
    assert retina[3][0] == pytest.approx(0.5, abs=1e-9)


def test_retina_wraps_across_the_rear_seam():
    """Bearings just either side of pi land in the first and last cells."""
    almost_behind = math.pi - 1e-6
    retina = whisker_retina([_entity(almost_behind)], WHISKERS)
    # Half a whisker past the last center: split between last and first.
    assert retina[WHISKERS - 1][0] == pytest.approx(0.5, abs=1e-3)
    assert retina[0][0] == pytest.approx(0.5, abs=1e-3)


def test_rotating_the_world_rotates_the_retina():
    """One whisker spacing of rotation shifts the retina one slot."""
    random.seed(13)
    bearings = [random.uniform(-math.pi, math.pi) for _ in range(20)]
    proximities = [random.uniform(0.1, 1.0) for _ in range(20)]

    base = whisker_retina(
        [_entity(b, p) for b, p in zip(bearings, proximities)], WHISKERS
    )
    spacing = 2 * math.pi / WHISKERS
    rotated = whisker_retina(
        [
            _entity(
                (b + spacing + math.pi) % (2 * math.pi) - math.pi, p
            )
            for b, p in zip(bearings, proximities)
        ],
        WHISKERS,
    )
    assert np.allclose(rotated, np.roll(base, 1, axis=0), atol=1e-9)


def test_kind_channel_carries_prox_weighted_kind():
    center = -math.pi + 0.5 * (2 * math.pi / WHISKERS)
    retina = whisker_retina(
        [_entity(center, proximity=0.5, kind=0.4)], WHISKERS
    )
    assert retina[0][1] == pytest.approx(0.5 * 0.4, abs=1e-9)


def test_vectorized_retina_matches_the_scalar_reference():
    random.seed(17)
    creatures = 5
    entity_count = 25

    all_entities = [
        [
            _entity(
                random.uniform(-math.pi, math.pi),
                random.uniform(-0.5, 1.0),  # masked prox may be garbage
                random.uniform(0.0, 1.0),
            )
            for _ in range(entity_count)
        ]
        for _ in range(creatures)
    ]
    visible = np.array(
        [
            [random.random() < 0.6 for _ in range(entity_count)]
            for _ in range(creatures)
        ]
    )

    batched = whisker_retina_all(
        np.array(all_entities), visible, WHISKERS
    )
    for c in range(creatures):
        seen = [e for e, v in zip(all_entities[c], visible[c]) if v]
        assert np.allclose(
            batched[c], whisker_retina(seen, WHISKERS), atol=1e-9
        )


def test_vectorized_retina_with_no_entities_is_silent():
    retina = whisker_retina_all(
        np.empty((3, 0, 4)), np.empty((3, 0), dtype=bool), WHISKERS
    )
    assert retina.shape == (3, WHISKERS, 2)
    assert not retina.any()


# --- scalar brain and specs ------------------------------------------


def test_conv_genome_length_is_kernel_plus_core():
    spec = ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,))
    # 4 filters x (3 whiskers x 2 channels + bias) = 28 kernel genes;
    # core reads the 8x4 feature map plus 3 extras.
    expected = 28 + MLPBrain.genome_length((8 * 4 + 3, 6, OUTPUTS))
    assert spec.genome_length(ENTITY_SENSES, OUTPUTS) == expected


def test_conv_wrong_genome_length_raises():
    spec = ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,))
    length = spec.genome_length(ENTITY_SENSES, OUTPUTS)
    with pytest.raises(ValueError):
        spec.build(ENTITY_SENSES, OUTPUTS, [0.0] * (length - 1))


def test_conv_empty_entity_set_is_valid_input():
    random.seed(23)
    spec = ConvBrainSpec(whiskers=8, kernel=3, filters=2, hidden=(6,))
    genome = random_genome(spec.genome_length(ENTITY_SENSES, OUTPUTS))
    brain = spec.build(ENTITY_SENSES, OUTPUTS, genome)

    outputs = brain.forward(([], [0.2, 0.8, 1.0]))
    assert len(outputs) == OUTPUTS
    assert all(-1.0 <= value <= 1.0 for value in outputs)


def test_conv_forward_matches_a_hand_built_reference():
    """Retina -> explicit circular conv -> MLPBrain on the map."""
    random.seed(23)
    whiskers, kernel, filters = 4, 3, 2
    spec = ConvBrainSpec(
        whiskers=whiskers, kernel=kernel, filters=filters, hidden=(6,)
    )
    genome = random_genome(spec.genome_length(ENTITY_SENSES, OUTPUTS))
    brain = spec.build(ENTITY_SENSES, OUTPUTS, genome)

    entities = [
        _entity(random.uniform(-math.pi, math.pi), random.uniform(0.1, 1.0))
        for _ in range(10)
    ]
    extras = [0.2, 0.8, 1.0]

    retina = whisker_retina(entities, whiskers)
    kernel_genes = filters * (kernel * 2 + 1)
    feature_map = []
    for position in range(whiskers):
        for f in range(filters):
            base = f * (kernel * 2 + 1)
            total = genome[base + kernel * 2]  # bias
            for j in range(kernel):
                cell = retina[(position + j - kernel // 2) % whiskers]
                total += genome[base + j * 2] * cell[0]
                total += genome[base + j * 2 + 1] * cell[1]
            feature_map.append(math.tanh(total))
    core = MLPBrain(
        (whiskers * filters + 3, 6, OUTPUTS), genome[kernel_genes:]
    )
    expected = core.forward(feature_map + extras)

    assert brain.forward((entities, extras)) == pytest.approx(
        expected, abs=1e-12
    )


def test_conv_segments_lead_with_the_kernel():
    spec = ConvRNNSpec(whiskers=8, kernel=3, filters=4, hidden=8)
    segments = spec.genome_segments(ENTITY_SENSES, OUTPUTS)

    names = [name for name, _ in segments]
    assert names[0] == "kernel"
    assert all(name.startswith("core.") for name in names[1:])
    assert segments[0][1] == list(range(28))

    combined = sorted(i for _name, indices in segments for i in indices)
    assert combined == list(range(spec.genome_length(ENTITY_SENSES, OUTPUTS)))


# --- vectorized batch ------------------------------------------------


def _scene(food_count, creature_count=6, size=1000.0):
    """A fake world and roster with food both in and out of view."""
    from antsim import config
    from antsim.food import Food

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
    world.creatures = creatures
    return world, creatures


def _assert_paths_agree(senses, world, creatures, spec, ticks=1):
    """The vectorized population path must match per-creature scalars."""
    genomes = [
        random_genome(spec.genome_length(senses, OUTPUTS)) for _ in creatures
    ]

    batch = spec.build_batch(senses, OUTPUTS, genomes)
    scalars = [spec.build(senses, OUTPUTS, genome) for genome in genomes]

    for _ in range(ticks):
        batched = batch.forward_all(senses.sense_all(world, creatures))
        scalar = [
            brain.forward(senses.sense(world, creature))
            for brain, creature in zip(scalars, creatures)
        ]

        assert len(batched) == len(creatures)
        for batch_row, scalar_row in zip(batched, scalar):
            assert batch_row == pytest.approx(scalar_row, abs=1e-9)


def test_conv_vectorized_path_matches_the_scalar_reference():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,)),
    )


def test_conv_vectorized_path_matches_with_a_field_of_view():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0, fov_degrees=120.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,)),
    )


def test_conv_vectorized_path_matches_with_no_food():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=0)
    _assert_paths_agree(
        senses, world, creatures,
        spec=ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,)),
    )


def test_conv_vectorized_path_matches_with_a_recurrent_core():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0, max_speed=180.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=ConvRNNSpec(whiskers=8, kernel=3, filters=4, hidden=8),
        ticks=5,
    )


def test_conv_spec_rejects_bad_shapes():
    with pytest.raises(ValueError, match="odd"):
        ConvBrainSpec(whiskers=8, kernel=2, filters=4, hidden=(6,))
    with pytest.raises(ValueError, match="exceed"):
        ConvBrainSpec(whiskers=3, kernel=5, filters=4, hidden=(6,))

    spec = ConvBrainSpec(whiskers=8, kernel=3, filters=4, hidden=(6,))
    wide = SimpleNamespace(tuple_width=5, extras_count=3)
    with pytest.raises(ValueError, match="tuple"):
        spec.genome_length(wide, OUTPUTS)
