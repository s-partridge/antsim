"""Tests for the attention-pooling brain."""

import math
import random
from types import SimpleNamespace

import pytest

from antsim.brain import AttentionBrain, AttnBrainSpec, AttnRNNSpec, MLPBrain
from antsim.evolution import random_genome

ENTITY_SENSES = SimpleNamespace(tuple_width=4, extras_count=3)
OUTPUTS = 2
EXTRAS = [0.2, 0.8, 1.0]
ENTITY_A = [0.0, 1.0, 0.6, 0.3]
ENTITY_B = [-0.7, 0.7, 0.2, 0.9]


def _brain(seed=31, queries=4, dim=4, hidden=(6,)):
    random.seed(seed)
    spec = AttnBrainSpec(queries=queries, dim=dim, hidden=hidden)
    genome = random_genome(spec.genome_length(ENTITY_SENSES, OUTPUTS))
    return spec.build(ENTITY_SENSES, OUTPUTS, genome)


def test_genome_length_is_attention_blocks_plus_core():
    spec = AttnBrainSpec(queries=4, dim=4, hidden=(6,))
    # 16 query genes, 20 key map, 20 value map, 8 null token; core
    # reads the 4x4 pool plus 3 extras.
    expected = 16 + 20 + 20 + 8 + MLPBrain.genome_length((4 * 4 + 3, 6, OUTPUTS))
    assert spec.genome_length(ENTITY_SENSES, OUTPUTS) == expected


def test_wrong_genome_length_raises():
    spec = AttnBrainSpec(queries=4, dim=4, hidden=(6,))
    length = spec.genome_length(ENTITY_SENSES, OUTPUTS)
    with pytest.raises(ValueError):
        spec.build(ENTITY_SENSES, OUTPUTS, [0.0] * (length + 1))


def test_pooling_is_permutation_invariant():
    brain = _brain()
    forward = brain.forward(([ENTITY_A, ENTITY_B], EXTRAS))
    backward = brain.forward(([ENTITY_B, ENTITY_A], EXTRAS))
    assert forward == pytest.approx(backward, abs=1e-12)


def test_empty_entity_set_pools_to_the_null_token():
    """No entities is valid input; attention lands on the null token."""
    brain = _brain()
    outputs = brain.forward(([], EXTRAS))
    assert len(outputs) == OUTPUTS
    assert all(-1.0 <= value <= 1.0 for value in outputs)


def test_clusters_read_differently_than_singletons():
    """The null token keeps softmax pooling density-sensitive: two
    identical entities pull more attention mass from it than one."""
    brain = _brain()
    single = brain.forward(([ENTITY_A], EXTRAS))
    cluster = brain.forward(([ENTITY_A, ENTITY_A], EXTRAS))
    assert single != cluster


def test_forward_matches_a_hand_built_reference():
    """Explicit key/value/softmax arithmetic -> MLPBrain on the pool."""
    random.seed(31)
    queries, dim, width = 2, 3, 4
    spec = AttnBrainSpec(queries=queries, dim=dim, hidden=(6,))
    genome = random_genome(spec.genome_length(ENTITY_SENSES, OUTPUTS))
    brain = spec.build(ENTITY_SENSES, OUTPUTS, genome)

    entities = [ENTITY_A, ENTITY_B]

    idx = 0
    query_vecs = [genome[idx + q * dim:idx + (q + 1) * dim] for q in range(queries)]
    idx += queries * dim
    key_map = []
    for _ in range(dim):
        key_map.append((genome[idx:idx + width], genome[idx + width]))
        idx += width + 1
    value_map = []
    for _ in range(dim):
        value_map.append((genome[idx:idx + width], genome[idx + width]))
        idx += width + 1
    null_key = genome[idx:idx + dim]
    idx += dim
    null_value = [math.tanh(g) for g in genome[idx:idx + dim]]
    idx += dim

    keys = [
        [sum(w * x for w, x in zip(ws, e)) + b for ws, b in key_map]
        for e in entities
    ] + [null_key]
    values = [
        [math.tanh(sum(w * x for w, x in zip(ws, e)) + b) for ws, b in value_map]
        for e in entities
    ] + [null_value]

    pooled = []
    for query in query_vecs:
        scores = [
            sum(q * k for q, k in zip(query, key)) / math.sqrt(dim)
            for key in keys
        ]
        peak = max(scores)
        exps = [math.exp(s - peak) for s in scores]
        total = sum(exps)
        for lane in range(dim):
            pooled.append(
                sum(e / total * v[lane] for e, v in zip(exps, values))
            )

    core = MLPBrain((queries * dim + 3, 6, OUTPUTS), genome[idx:])
    expected = core.forward(pooled + EXTRAS)

    assert brain.forward((entities, EXTRAS)) == pytest.approx(
        expected, abs=1e-12
    )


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


def test_vectorized_path_matches_the_scalar_reference():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=AttnBrainSpec(queries=4, dim=4, hidden=(6,)),
    )


def test_vectorized_path_matches_with_a_field_of_view():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0, fov_degrees=120.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=AttnBrainSpec(queries=4, dim=4, hidden=(6,)),
    )


def test_vectorized_path_matches_with_no_food():
    """Attention over an empty world lands on the null token, both paths."""
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0)
    world, creatures = _scene(food_count=0, creature_count=1)
    _assert_paths_agree(
        senses, world, creatures,
        spec=AttnBrainSpec(queries=4, dim=4, hidden=(6,)),
    )


def test_vectorized_path_matches_with_a_recurrent_core():
    from antsim.senses import EntityVision

    senses = EntityVision(vision_range=300.0, max_speed=180.0)
    world, creatures = _scene(food_count=40)
    _assert_paths_agree(
        senses, world, creatures,
        spec=AttnRNNSpec(queries=4, dim=4, hidden=8),
        ticks=5,
    )


def test_segments_name_the_attention_blocks_and_partition():
    spec = AttnRNNSpec(queries=4, dim=4, hidden=8)
    segments = spec.genome_segments(ENTITY_SENSES, OUTPUTS)

    names = [name for name, _ in segments]
    assert names[:4] == ["queries", "key_map", "value_map", "null_token"]
    assert all(name.startswith("core.") for name in names[4:])

    combined = sorted(i for _name, indices in segments for i in indices)
    assert combined == list(range(spec.genome_length(ENTITY_SENSES, OUTPUTS)))
