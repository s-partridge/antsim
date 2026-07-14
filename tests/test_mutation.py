"""Tests for mutation strategies."""

import random

from antsim.mutation import (
    DEFAULT_MUTATION_SIGMA,
    AnnealedMutation,
    SelfAdaptiveMutation,
    StaticMutation,
)


def _flat_history(records, tail_value=10.0, tail_length=0):
    """History whose best-series is `records` followed by a flat tail."""
    history = [(value, value / 2) for value in records]
    history += [(tail_value, tail_value / 2)] * tail_length
    return history


def test_static_layout_is_transparent():
    strategy = StaticMutation()
    genome = strategy.random_genome(20)
    assert strategy.extra_gene_count == 0
    assert len(genome) == 20
    assert strategy.brain_genes(genome) is genome


def test_annealed_polishes_right_after_a_record():
    strategy = AnnealedMutation(window=10, min_factor=0.25)

    # Newest generation set the record: stall = 0 -> minimum factor.
    strategy.observe_generation(_flat_history([100.0, 200.0, 300.0]))

    assert strategy.sigma_factor == 0.25


def test_annealed_grows_with_stagnation():
    strategy = AnnealedMutation(window=10, min_factor=0.25)

    # Record at 300, then 5 stalled generations.
    strategy.observe_generation(
        _flat_history([100.0, 300.0], tail_value=250.0, tail_length=5)
    )

    assert abs(strategy.sigma_factor - (0.25 + 0.75 * 5 / 10)) < 1e-9


def test_annealed_bursts_after_a_long_stall():
    strategy = AnnealedMutation(window=10, burst_factor=3.0)

    strategy.observe_generation(
        _flat_history([300.0], tail_value=250.0, tail_length=10)
    )

    assert strategy.sigma_factor == 3.0


def test_annealed_resets_on_empty_history():
    strategy = AnnealedMutation()
    strategy.observe_generation([])
    assert strategy.sigma_factor == 1.0


def test_self_adaptive_layout():
    strategy = SelfAdaptiveMutation()
    genome = strategy.random_genome(20)

    assert strategy.extra_gene_count == 1
    assert len(genome) == 21
    assert genome[0] == DEFAULT_MUTATION_SIGMA
    assert strategy.brain_genes(genome) == genome[1:]


def test_self_adaptive_mutation_keeps_layout_and_clamps_sigma():
    random.seed(3)
    strategy = SelfAdaptiveMutation(floor=0.02, ceil=1.0)
    genome = strategy.random_genome(20)

    for _ in range(50):
        genome = strategy.mutate(genome)
        assert len(genome) == 21
        assert 0.02 <= genome[0] <= 1.0


def test_self_adaptive_sigma_gene_evolves():
    """The sigma gene actually moves under log-normal perturbation."""
    random.seed(5)
    strategy = SelfAdaptiveMutation()
    genome = strategy.random_genome(20)

    mutated = strategy.mutate(genome)

    assert mutated[0] != genome[0]
