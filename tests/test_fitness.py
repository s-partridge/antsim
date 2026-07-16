"""Tests for fitness policies."""

from types import SimpleNamespace

import pytest

from antsim.fitness import (
    AbsorbedRate,
    FoodRate,
    FoodTotal,
    Grouping,
    MeanEnergy,
    Spacing,
    Thrift,
)


def _creature(**counters):
    """A finished trial's counters; unspecified ones default to zero."""
    defaults = dict(
        food_eaten=0.0,
        time_alive=0.0,
        alive=False,
        energy_spent=0.0,
        energy_absorbed=0.0,
        energy_integral=0.0,
        neighbor_seconds=0.0,
        isolation_integral=0.0,
    )
    return SimpleNamespace(**{**defaults, **counters})


def test_food_total_matches_the_original_formula():
    creature = _creature(food_eaten=3.0, time_alive=12.5)
    assert FoodTotal().score(creature, 20.0) == 312.5


def test_food_rate_is_trial_length_invariant():
    """The same eating pace scores identically at any trial length."""
    short = _creature(food_eaten=2.0)
    long = _creature(food_eaten=12.0)
    assert FoodRate().score(short, 20.0) == FoodRate().score(long, 120.0)


def test_absorbed_rate_counts_banked_energy_per_second():
    creature = _creature(energy_absorbed=240.0)
    assert AbsorbedRate().score(creature, 20.0) == 12.0


def test_absorbed_rate_is_trial_length_invariant():
    short = _creature(energy_absorbed=100.0)
    long = _creature(energy_absorbed=600.0)
    assert AbsorbedRate().score(short, 20.0) == AbsorbedRate().score(long, 120.0)


def test_mean_energy_is_the_integral_over_the_trial():
    creature = _creature(energy_integral=1500.0)
    assert MeanEnergy().score(creature, 20.0) == 75.0


def test_thrift_rewards_conversion_per_survival():
    creature = _creature(
        time_alive=10.0, energy_spent=80.0, energy_absorbed=100.0
    )
    assert Thrift().score(creature, 20.0) == pytest.approx(0.5 * 1.25)


def test_thrift_scores_torpor_zero():
    """Sitting still spends little and absorbs nothing: exactly zero."""
    torpid = _creature(time_alive=20.0, energy_spent=80.0)
    assert Thrift().score(torpid, 20.0) == 0.0


def test_thrift_with_nothing_spent_is_zero_not_a_crash():
    assert Thrift().score(_creature(), 20.0) == 0.0


def test_any_survivor_outranks_every_casualty():
    """The survival gate is lexicographic: tier one is finishing."""
    plain_survivor = _creature(alive=True, time_alive=20.0)
    popular_casualty = _creature(
        alive=False, time_alive=19.9, neighbor_seconds=400.0
    )
    policy = Grouping()
    assert policy.score(plain_survivor, 20.0) > policy.score(
        popular_casualty, 20.0
    )


def test_idle_survivors_do_not_clear_the_gate():
    """Surviving on the starting tank alone earns no style points."""
    idle_and_popular = _creature(
        alive=True, time_alive=20.0, neighbor_seconds=400.0
    )
    fed_loner = _creature(
        alive=True, time_alive=20.0, food_eaten=1.0, neighbor_seconds=0.0
    )
    policy = Grouping()
    assert policy.score(fed_loner, 20.0) > policy.score(
        idle_and_popular, 20.0
    )


def test_underfed_survivors_rank_by_how_much_they_ate():
    """Below the quota, the gradient points at food, not at style."""
    hungrier = _creature(alive=True, time_alive=20.0, food_eaten=0.25)
    less_hungry = _creature(alive=True, time_alive=20.0, food_eaten=0.75)
    policy = Spacing()
    assert policy.score(less_hungry, 20.0) > policy.score(hungrier, 20.0)


def test_casualties_rank_by_survival_time():
    early = _creature(alive=False, time_alive=5.0)
    late = _creature(alive=False, time_alive=15.0)
    assert Spacing().score(late, 20.0) > Spacing().score(early, 20.0)


def test_grouping_ranks_fed_survivors_by_mean_company():
    loner = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, neighbor_seconds=10.0
    )
    social = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, neighbor_seconds=60.0
    )
    assert Grouping().score(social, 20.0) > Grouping().score(loner, 20.0)


def test_spacing_ranks_fed_survivors_by_mean_elbow_room():
    crowded = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, isolation_integral=200.0
    )
    spread = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, isolation_integral=900.0
    )
    assert Spacing().score(spread, 20.0) > Spacing().score(crowded, 20.0)
