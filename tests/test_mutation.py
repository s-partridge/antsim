"""Tests for mutation strategies."""

import random

import antsim.config as config
from antsim.mutation import (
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


def test_annealed_polishes_right_after_a_record(monkeypatch):
    monkeypatch.setattr(config, "ANNEAL_WINDOW", 10)
    monkeypatch.setattr(config, "ANNEAL_MIN_FACTOR", 0.25)
    strategy = AnnealedMutation()

    # Newest generation set the record: stall = 0 -> minimum factor.
    strategy.observe_generation(_flat_history([100.0, 200.0, 300.0]))

    assert strategy.sigma_factor == 0.25


def test_annealed_grows_with_stagnation(monkeypatch):
    monkeypatch.setattr(config, "ANNEAL_WINDOW", 10)
    monkeypatch.setattr(config, "ANNEAL_MIN_FACTOR", 0.25)
    strategy = AnnealedMutation()

    # Record at 300, then 5 stalled generations.
    strategy.observe_generation(
        _flat_history([100.0, 300.0], tail_value=250.0, tail_length=5)
    )

    assert abs(strategy.sigma_factor - (0.25 + 0.75 * 5 / 10)) < 1e-9


def test_annealed_bursts_after_a_long_stall(monkeypatch):
    monkeypatch.setattr(config, "ANNEAL_WINDOW", 10)
    monkeypatch.setattr(config, "ANNEAL_BURST_FACTOR", 3.0)
    strategy = AnnealedMutation()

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
    assert genome[0] == config.MUTATION_SIGMA
    assert strategy.brain_genes(genome) == genome[1:]


def test_self_adaptive_mutation_keeps_layout_and_clamps_sigma(monkeypatch):
    monkeypatch.setattr(config, "SIGMA_FLOOR", 0.02)
    monkeypatch.setattr(config, "SIGMA_CEIL", 1.0)
    random.seed(3)
    strategy = SelfAdaptiveMutation()
    genome = strategy.random_genome(20)

    for _ in range(50):
        genome = strategy.mutate(genome)
        assert len(genome) == 21
        assert 0.02 <= genome[0] <= 1.0


def test_self_adaptive_sigma_gene_evolves(monkeypatch):
    """The sigma gene actually moves under log-normal perturbation."""
    random.seed(5)
    strategy = SelfAdaptiveMutation()
    genome = strategy.random_genome(20)

    mutated = strategy.mutate(genome)

    assert mutated[0] != genome[0]
