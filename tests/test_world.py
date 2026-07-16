"""Tests for World's trial and generation lifecycle."""

import random

import pytest

from antsim import config
from antsim.persistence import LineageStore
from antsim.population import Population
from antsim.species import load_species
from antsim.world import World

SPECIES = load_species()

TICK = 1.0 / 60.0
CREATURE_COUNT = 4
FOOD_COUNT = 3


def _make_world(tmp_path, trials, food_count=FOOD_COUNT):
    """Build a small, fast, fully sandboxed world (no real save I/O)."""
    random.seed(1234)
    store = LineageStore(tmp_path, tmp_path, save_enabled=False, log_enabled=False)
    population = Population(
        SPECIES["ant"],
        store,
        size=CREATURE_COUNT,
        trials_per_generation=trials,
        elite_count=2,
        tournament_k=3,
    )
    world = World(
        200,
        200,
        population,
        food_count=food_count,
        # Three 1/60s ticks cross this threshold, so each trial is 3 ticks.
        generation_seconds=0.05,
    )
    world.set_up()
    return world


def _run_one_trial(world):
    for _ in range(3):
        world._on_fixed_update(TICK)


def test_trials_cycle_within_a_generation(tmp_path):
    """Trials advance without breeding; only the last trial ends the generation."""
    world = _make_world(tmp_path, trials=2)
    population = world.population
    assert (population.generation, population.trial) == (0, 1)

    _run_one_trial(world)
    assert (population.generation, population.trial) == (0, 2)
    assert population.history == []

    _run_one_trial(world)
    assert (population.generation, population.trial) == (1, 1)
    assert len(population.history) == 1


def test_fitness_is_averaged_across_trials(tmp_path):
    """Recorded fitness is the per-trial average, not the sum."""
    # An empty world: with no food to find, fitness is pure survival
    # time by construction, so the assertion below can't be perturbed
    # by spawn luck, the seed, or how food happens to be scattered.
    world = _make_world(tmp_path, trials=3, food_count=0)
    for _ in range(3):
        _run_one_trial(world)

    population = world.population
    assert population.generation == 1
    # 3 ticks of survival per trial, averaged across trials = 3 ticks.
    expected = 3 * TICK
    assert abs(population.last_best - expected) < 1e-9
    assert abs(population.last_avg - expected) < 1e-9


def test_entities_are_children_of_world(tmp_path):
    """Creatures and food live in the element tree, replaced each respawn."""
    world = _make_world(tmp_path, trials=1)
    assert set(world._children) == set(world.creatures) | set(world.foods)
    assert len(world._children) == CREATURE_COUNT + FOOD_COUNT

    old_children = set(world._children)
    _run_one_trial(world)
    assert set(world._children) == set(world.creatures) | set(world.foods)
    assert set(world._children).isdisjoint(old_children)


def test_one_pellet_is_shared_between_claimants(tmp_path):
    """Food is rival but divisible: two creatures on one pellet halve it."""
    world = _make_world(tmp_path, trials=1)
    pellet = world.foods[0]
    pellet.x, pellet.y = 100.0, 100.0
    # Park the rest of the food far away so it can't interfere.
    for other in world.foods[1:]:
        other.x, other.y = 190.0, 190.0

    near, far = world.creatures[0], world.creatures[1]
    near.x, near.y = 102.0, 100.0   # 2px from the pellet
    far.x, far.y = 108.0, 100.0     # 8px — also within EAT_DISTANCE
    near.energy = far.energy = 10.0
    for bystander in world.creatures[2:]:
        bystander.x, bystander.y = 10.0, 10.0

    world._resolve_eating(world.creatures)

    # Equal shares regardless of distance: within a tick there is no
    # "first", so the closer creature earns no privilege.
    assert near.food_eaten == far.food_eaten == 0.5
    expected_energy = 10.0 + config.FOOD_ENERGY / 2
    assert near.energy == far.energy == expected_energy


def test_a_lone_claimant_gets_the_whole_pellet(tmp_path):
    world = _make_world(tmp_path, trials=1)
    world.foods[0].x, world.foods[0].y = 100.0, 100.0
    for other in world.foods[1:]:
        other.x, other.y = 190.0, 190.0

    eater = world.creatures[0]
    eater.x, eater.y = 102.0, 100.0
    eater.energy = 10.0
    for bystander in world.creatures[1:]:
        bystander.x, bystander.y = 10.0, 10.0

    world._resolve_eating(world.creatures)

    assert eater.food_eaten == 1.0
    assert eater.energy == 10.0 + config.FOOD_ENERGY


def test_a_creature_eats_at_most_one_pellet_per_tick(tmp_path):
    world = _make_world(tmp_path, trials=1)
    creature = world.creatures[0]
    creature.x, creature.y = 100.0, 100.0
    for food in world.foods:
        food.x, food.y = 101.0, 100.0  # every pellet within reach
    for bystander in world.creatures[1:]:
        bystander.x, bystander.y = 10.0, 10.0

    world._resolve_eating([creature])

    assert creature.food_eaten == 1.0


def test_energy_accounting_tracks_spend_and_integral(tmp_path):
    """Every drained unit is booked, and the integral samples post-drain."""
    world = _make_world(tmp_path, trials=1, food_count=0)
    creature = world.creatures[0]
    start = creature.energy

    world._on_fixed_update(TICK)

    drained = start - creature.energy
    assert drained > 0
    assert creature.energy_spent == pytest.approx(drained, abs=1e-12)
    assert creature.energy_integral == pytest.approx(
        creature.energy * TICK, abs=1e-12
    )


def test_eating_at_a_full_tank_absorbs_nothing(tmp_path):
    world = _make_world(tmp_path, trials=1)
    world.foods[0].x, world.foods[0].y = 100.0, 100.0
    for other in world.foods[1:]:
        other.x, other.y = 190.0, 190.0

    eater = world.creatures[0]
    eater.x, eater.y = 102.0, 100.0
    eater.energy = config.ENERGY_MAX
    for bystander in world.creatures[1:]:
        bystander.x, bystander.y = 10.0, 10.0

    world._resolve_eating([eater])

    assert eater.food_eaten == 1.0       # the pellet is still consumed
    assert eater.energy_absorbed == 0.0  # but none of it was banked
    assert eater.energy == config.ENERGY_MAX


def test_a_partial_meal_banks_only_what_fits(tmp_path):
    world = _make_world(tmp_path, trials=1)
    world.foods[0].x, world.foods[0].y = 100.0, 100.0
    for other in world.foods[1:]:
        other.x, other.y = 190.0, 190.0

    eater = world.creatures[0]
    eater.x, eater.y = 102.0, 100.0
    eater.energy = config.ENERGY_MAX - 10.0  # room for 10 of the 50
    for bystander in world.creatures[1:]:
        bystander.x, bystander.y = 10.0, 10.0

    world._resolve_eating([eater])

    assert eater.energy_absorbed == 10.0
    assert eater.energy == config.ENERGY_MAX


def test_company_uses_the_half_weight_kernel(tmp_path):
    """A peer weighs R/(R+d): 1.0 at contact, 0.5 at NEIGHBOR_RADIUS."""
    world = _make_world(tmp_path, trials=1)
    radius = config.NEIGHBOR_RADIUS
    a, b, c, _ = world.creatures
    a.x, a.y = 50.0, 50.0
    b.x, b.y = 50.0 + radius, 50.0          # exactly the half-weight scale
    c.x, c.y = 50.0 + 3 * radius, 50.0      # distant, but never weightless

    world._accumulate_neighbor_stats([a, b, c], TICK)

    # a's company: 0.5 from b, plus the long tail from c at 3R.
    tail = radius / (radius + 3 * radius)
    assert a.company_integral == pytest.approx((0.5 + tail) * TICK)
    # Dispersal is the mean complement across peers, in [0, 1].
    assert a.dispersal_integral == pytest.approx(
        (1.0 - (0.5 + tail) / 2) * TICK
    )


def test_the_kernel_has_no_cutoff(tmp_path):
    """Approaching from any distance pays — no dead zone to cross."""
    world = _make_world(tmp_path, trials=1)
    a, far, farther, _ = world.creatures
    a.x, a.y = 10.0, 10.0
    far.x, far.y = 150.0, 10.0
    farther.x, farther.y = 190.0, 10.0

    world._accumulate_neighbor_stats([a, far], TICK)
    company_far = a.company_integral

    a.company_integral = 0.0
    world._accumulate_neighbor_stats([a, farther], TICK)

    assert company_far > a.company_integral > 0.0


def test_dead_creatures_are_nobodys_neighbors(tmp_path):
    """Only the living list participates in neighbor accounting."""
    world = _make_world(tmp_path, trials=1)
    a, b, dead, _ = world.creatures
    a.x, a.y = 50.0, 50.0
    b.x, b.y = 60.0, 50.0
    dead.x, dead.y = 55.0, 50.0  # between them, but not counted

    world._accumulate_neighbor_stats([a, b], TICK)

    radius = config.NEIGHBOR_RADIUS
    weight = radius / (radius + 10.0)
    assert a.company_integral == pytest.approx(weight * TICK)
    assert b.company_integral == pytest.approx(weight * TICK)
    assert dead.company_integral == 0.0
    assert a.dispersal_integral == pytest.approx((1.0 - weight) * TICK)


def test_a_lone_survivor_is_maximally_dispersed(tmp_path):
    world = _make_world(tmp_path, trials=1)
    loner = world.creatures[0]

    world._accumulate_neighbor_stats([loner], TICK)

    assert loner.company_integral == 0.0
    assert loner.dispersal_integral == 1.0 * TICK


def test_single_trial_matches_old_behavior(tmp_path):
    """trials_per_generation=1 degrades to one trial per generation."""
    world = _make_world(tmp_path, trials=1)
    _run_one_trial(world)
    assert (world.population.generation, world.population.trial) == (1, 1)
