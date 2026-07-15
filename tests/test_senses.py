"""Tests for sensor suites: whiskers, compasses, and entity vision."""

import math
import random
from types import SimpleNamespace

import pytest

from antsim import config
from antsim.food import Food
from antsim.senses import (
    FOOD_KIND,
    EntityVision,
    FoodCompass,
    SpeedAwareCompass,
    WhiskerSenses,
    kind_tag,
)


def _world(foods, width=1000, height=1000):
    # An empty roster: these tests pin food-only sensing behavior.
    return SimpleNamespace(
        foods=foods, creatures=[], width=width, height=height
    )


def _creature(x=500.0, y=500.0, heading=0.0):
    return SimpleNamespace(
        x=x, y=y, heading=heading, energy=config.ENERGY_MAX, speed=0.0
    )


def _whiskers():
    return WhiskerSenses(sector_count=5, fov_degrees=240.0, vision_range=300.0)


def test_input_count_matches_vector_length():
    senses = _whiskers()
    inputs = senses.sense(_world([Food(600.0, 500.0)]), _creature())
    assert len(inputs) == senses.input_count == 8


def test_food_dead_ahead_lights_center_sector_only():
    inputs = _whiskers().sense(_world([Food(650.0, 500.0)]), _creature(heading=0.0))
    sectors = inputs[:5]
    assert sectors[2] == 0.5  # 150px away / 300 range
    assert sectors[0] == sectors[1] == sectors[3] == sectors[4] == 0.0


def test_food_behind_is_invisible():
    # Heading +x; food directly behind (-x) falls outside the 240° arc.
    inputs = _whiskers().sense(_world([Food(400.0, 500.0)]), _creature(heading=0.0))
    assert inputs[:5] == [0.0] * 5


def test_food_beyond_vision_range_is_invisible():
    inputs = _whiskers().sense(_world([Food(900.0, 500.0)]), _creature(heading=0.0))
    assert inputs[:5] == [0.0] * 5


def test_closer_food_reads_stronger():
    whiskers = _whiskers()
    near = whiskers.sense(_world([Food(560.0, 500.0)]), _creature())[2]
    far = whiskers.sense(_world([Food(740.0, 500.0)]), _creature())[2]
    assert near > far > 0.0


def test_wall_ahead_reads_proximity():
    # 100px from the right wall, facing it: proximity 1 - 100/300.
    inputs = _whiskers().sense(_world([]), _creature(x=900.0, heading=0.0))
    wall = inputs[5]
    assert abs(wall - (1.0 - 100.0 / 300.0)) < 1e-9


def test_wall_beyond_range_reads_zero():
    # Center of a 1000px world facing +x: wall is 500px away, range 300.
    inputs = _whiskers().sense(_world([]), _creature(heading=0.0))
    assert inputs[5] == 0.0


def test_wall_behind_reads_zero():
    # Near the left wall but facing away from it (+x): ahead is 900px clear...
    # but the arc doesn't matter here — wall input is straight ahead only.
    inputs = _whiskers().sense(_world([]), _creature(x=100.0, heading=0.0))
    assert inputs[5] == 0.0


def test_whiskers_with_no_food_read_silence():
    """An empty world is all-zero wedges — no special case needed."""
    inputs = _whiskers().sense(_world([]), _creature())
    assert inputs[:5] == [0.0] * 5


def test_compass_with_no_food_reads_zero_bearing_saturated_distance():
    """No food anywhere: needle points nowhere, distance channel maxed."""
    world = SimpleNamespace(foods=[], nearest_food=lambda creature: None)
    inputs = FoodCompass(vision_range=400.0).sense(world, _creature())
    assert inputs == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_wall_proximity_when_facing_up():
    # 60px below the top edge (y grows downward in screen space, but the
    # sensor only cares about ray-to-boundary distance): heading -y.
    inputs = _whiskers().sense(
        _world([]), _creature(y=60.0, heading=-math.pi / 2)
    )
    wall = inputs[5]
    assert abs(wall - (1.0 - 60.0 / 300.0)) < 1e-9


class _FakeWorld:
    """A world with just what senses read, including a real nearest_food."""

    def __init__(self, foods, width=1000.0, height=1000.0):
        self.foods = foods
        self.width = width
        self.height = height

    def nearest_food(self, creature):
        if not self.foods:
            return None

        def squared_distance_to(food):
            return (food.x - creature.x) ** 2 + (food.y - creature.y) ** 2

        return min(self.foods, key=squared_distance_to)


def _scene(food_count, creature_count=6, size=1000.0):
    """A fake world and roster, seeded for repeatability."""
    random.seed(17)
    world = _FakeWorld(
        [
            Food(random.uniform(0, size), random.uniform(0, size))
            for _ in range(food_count)
        ],
        width=size,
        height=size,
    )
    creatures = [
        _creature(
            x=random.uniform(0, size),
            y=random.uniform(0, size),
            heading=random.uniform(-math.pi, math.pi),
        )
        for _ in range(creature_count)
    ]
    for creature in creatures:
        creature.energy = random.uniform(1.0, config.ENERGY_MAX)
        creature.speed = random.uniform(0.0, 200.0)
    return world, creatures


@pytest.mark.parametrize("food_count", [40, 1, 0])
@pytest.mark.parametrize(
    "senses",
    [
        FoodCompass(vision_range=400.0),
        SpeedAwareCompass(vision_range=400.0, max_speed=180.0),
        WhiskerSenses(sector_count=5, fov_degrees=240.0, vision_range=300.0),
    ],
    ids=["compass", "speed_compass", "whiskers"],
)
def test_sense_all_matches_sense(senses, food_count):
    """The vectorized population path agrees with the scalar reference."""
    world, creatures = _scene(food_count=food_count)

    batched = senses.sense_all(world, creatures)
    scalar = [senses.sense(world, creature) for creature in creatures]

    assert len(batched) == len(creatures)
    for batch_row, scalar_row in zip(batched, scalar):
        assert list(batch_row) == pytest.approx(scalar_row, abs=1e-9)


def test_kind_tag_is_stable_and_bounded():
    assert kind_tag("food") == kind_tag("food") == FOOD_KIND
    assert 0.0 <= kind_tag("food") < 1.0
    assert kind_tag("food") != kind_tag("dragonfly")


def test_entity_vision_reports_one_tuple_per_visible_entity():
    vision = EntityVision(vision_range=400.0)
    world = _world([Food(650.0, 500.0), Food(500.0, 700.0), Food(999.0, 500.0)])

    entities, extras = vision.sense(world, _creature(heading=0.0))

    # The 999px pellet is beyond range; the other two each get a tuple.
    assert len(entities) == 2
    assert all(len(entity) == vision.tuple_width == 4 for entity in entities)
    assert len(extras) == vision.extras_count == 3


def test_entity_vision_tuple_is_egocentric():
    vision = EntityVision(vision_range=400.0)
    world = _world([Food(650.0, 500.0)])  # dead ahead, 150px

    (entity,), _extras = vision.sense(world, _creature(heading=0.0))

    sin_bearing, cos_bearing, proximity, kind = entity
    assert abs(sin_bearing) < 1e-9
    assert abs(cos_bearing - 1.0) < 1e-9
    assert proximity == 1.0 - 150.0 / 400.0
    assert kind == FOOD_KIND


def test_entity_vision_fov_hides_food_behind():
    behind = _world([Food(400.0, 500.0)])

    omni = EntityVision(vision_range=400.0)
    entities, _ = omni.sense(behind, _creature(heading=0.0))
    assert len(entities) == 1  # omnidirectional by default

    arc = EntityVision(vision_range=400.0, fov_degrees=180.0)
    entities, _ = arc.sense(behind, _creature(heading=0.0))
    assert entities == []


def test_entity_vision_empty_world_is_an_empty_set():
    entities, extras = EntityVision(vision_range=400.0).sense(
        _world([]), _creature()
    )
    assert entities == []
    assert len(extras) == 3
