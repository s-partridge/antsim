"""Tests for the whisker retina and the whisker convolution brain."""

import math
import random

import numpy as np
import pytest

from antsim.brain import whisker_retina, whisker_retina_all

WHISKERS = 8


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
