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
        company_integral=0.0,
        dispersal_integral=0.0,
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


def test_freeloaders_score_a_flat_zero():
    """Surviving without eating at all ranks below every casualty."""
    freeloader = _creature(
        alive=True, time_alive=20.0, company_integral=400.0
    )
    brief_casualty = _creature(alive=False, time_alive=0.5)
    policy = Grouping()
    assert policy.score(freeloader, 20.0) == 0.0
    assert policy.score(brief_casualty, 20.0) > 0.0


def test_casualties_score_their_survival_fraction_below_one():
    nearly_made_it = _creature(alive=False, time_alive=19.9)
    assert Spacing().score(nearly_made_it, 20.0) == pytest.approx(0.995)
    assert Spacing().score(nearly_made_it, 20.0) < 1.0


def test_any_eating_survivor_outranks_every_casualty():
    """One nibble plus a finished trial beats dying at the buzzer."""
    nibbler = _creature(alive=True, time_alive=20.0, food_eaten=0.1)
    late_casualty = _creature(alive=False, time_alive=19.9)
    policy = Grouping()
    assert policy.score(nibbler, 20.0) > policy.score(late_casualty, 20.0)


def test_underfed_survivors_rank_by_how_much_they_ate():
    """Below the quota, the gradient points at food, not at style."""
    hungrier = _creature(alive=True, time_alive=20.0, food_eaten=0.25)
    less_hungry = _creature(alive=True, time_alive=20.0, food_eaten=0.75)
    policy = Spacing()
    assert policy.score(less_hungry, 20.0) > policy.score(hungrier, 20.0)


def test_style_only_pays_above_the_meal_quota():
    """A popular underfed survivor loses to a fed survivor with none."""
    popular_nibbler = _creature(
        alive=True, time_alive=20.0, food_eaten=0.5, company_integral=400.0
    )
    fed_loner = _creature(
        alive=True, time_alive=20.0, food_eaten=1.0, company_integral=0.0
    )
    policy = Grouping()
    assert policy.score(fed_loner, 20.0) > policy.score(
        popular_nibbler, 20.0
    )


def test_casualties_rank_by_survival_time():
    early = _creature(alive=False, time_alive=5.0)
    late = _creature(alive=False, time_alive=15.0)
    assert Spacing().score(late, 20.0) > Spacing().score(early, 20.0)


def test_grouping_ranks_fed_survivors_by_mean_company():
    loner = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, company_integral=10.0
    )
    social = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, company_integral=60.0
    )
    assert Grouping().score(social, 20.0) > Grouping().score(loner, 20.0)


def test_spacing_ranks_fed_survivors_by_mean_dispersal():
    crowded = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, dispersal_integral=8.0
    )
    spread = _creature(
        alive=True, time_alive=20.0, food_eaten=2.0, dispersal_integral=19.0
    )
    assert Spacing().score(spread, 20.0) > Spacing().score(crowded, 20.0)


def test_the_bonus_multiplies_appetite_and_style():
    """Balance beats specialization: the product punishes extremes."""
    # Mean company 1.0 but nine pellets vs mean company 4.0 on four:
    # sqrt(9 x 1) = 3 < sqrt(4 x 4) = 4.
    specialist = _creature(
        alive=True, time_alive=20.0, food_eaten=9.0, company_integral=20.0
    )
    balanced = _creature(
        alive=True, time_alive=20.0, food_eaten=4.0, company_integral=80.0
    )
    policy = Grouping()
    assert policy.score(balanced, 20.0) > policy.score(specialist, 20.0)


def test_food_weight_zero_reproduces_pure_style():
    """The knob's floor is the old behavior: only company counts."""
    hungry_social = _creature(
        alive=True, time_alive=20.0, food_eaten=1.0, company_integral=60.0
    )
    fed_loner = _creature(
        alive=True, time_alive=20.0, food_eaten=9.0, company_integral=20.0
    )
    policy = Grouping(food_weight=0.0)
    assert policy.score(hungry_social, 20.0) > policy.score(fed_loner, 20.0)


def test_food_weight_outside_unit_range_is_rejected():
    with pytest.raises(ValueError, match="food_weight"):
        Grouping(food_weight=1.5)
    with pytest.raises(ValueError, match="food_weight"):
        Spacing(food_weight=-0.1)
