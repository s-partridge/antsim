"""Tests for World's trial and generation lifecycle."""

import random

import antsim.config as config
from antsim.mutation import StaticMutation
from antsim.organism import ORGANISMS
from antsim.population import Population
from antsim.world import World

TICK = 1.0 / 60.0


def _make_world(monkeypatch, tmp_path, trials):
    """Build a small, fast, fully sandboxed world (no real save I/O)."""
    # Deterministic spawns: with this seed nobody starts on top of food,
    # which test_fitness_is_averaged_across_trials relies on.
    random.seed(1234)
    monkeypatch.setattr(config, "SAVE_ENABLED", False)
    monkeypatch.setattr(config, "FITNESS_LOG_ENABLED", False)
    monkeypatch.setattr(config, "SAVE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "FITNESS_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CREATURE_COUNT", 4)
    monkeypatch.setattr(config, "FOOD_COUNT", 3)
    # Three 1/60s ticks cross this threshold, so each trial is 3 ticks.
    monkeypatch.setattr(config, "GENERATION_SECONDS", 0.05)
    monkeypatch.setattr(config, "TRIALS_PER_GENERATION", trials)

    world = World(200, 200, Population(ORGANISMS["ant"], StaticMutation()))
    world.set_up()
    return world


def _run_one_trial(world):
    for _ in range(3):
        world._on_fixed_update(TICK)


def test_trials_cycle_within_a_generation(monkeypatch, tmp_path):
    """Trials advance without breeding; only the last trial ends the generation."""
    world = _make_world(monkeypatch, tmp_path, trials=2)
    population = world.population
    assert (population.generation, population.trial) == (0, 1)

    _run_one_trial(world)
    assert (population.generation, population.trial) == (0, 2)
    assert population.history == []

    _run_one_trial(world)
    assert (population.generation, population.trial) == (1, 1)
    assert len(population.history) == 1


def test_fitness_is_averaged_across_trials(monkeypatch, tmp_path):
    """Recorded fitness is the per-trial average, not the sum."""
    world = _make_world(monkeypatch, tmp_path, trials=3)
    for _ in range(3):
        _run_one_trial(world)

    population = world.population
    assert population.generation == 1
    # Nobody can eat in 3 ticks, so fitness is pure survival time:
    # 3 ticks per trial, averaged across trials = still 3 ticks.
    expected = 3 * TICK
    assert abs(population.last_best - expected) < 1e-9
    assert abs(population.last_avg - expected) < 1e-9


def test_entities_are_children_of_world(monkeypatch, tmp_path):
    """Creatures and food live in the element tree, replaced each respawn."""
    world = _make_world(monkeypatch, tmp_path, trials=1)
    assert set(world._children) == set(world.creatures) | set(world.foods)
    assert len(world._children) == config.CREATURE_COUNT + config.FOOD_COUNT

    old_children = set(world._children)
    _run_one_trial(world)
    assert set(world._children) == set(world.creatures) | set(world.foods)
    assert set(world._children).isdisjoint(old_children)


def test_single_trial_matches_old_behavior(monkeypatch, tmp_path):
    """TRIALS_PER_GENERATION=1 degrades to one trial per generation."""
    world = _make_world(monkeypatch, tmp_path, trials=1)
    _run_one_trial(world)
    assert (world.population.generation, world.population.trial) == (1, 1)
