"""Tests for the genetic-algorithm operators."""

import random

from antsim import evolution
from antsim.mutation import StaticMutation


def test_random_genome_length_and_range():
    genome = evolution.random_genome(50)
    assert len(genome) == 50
    assert all(-1.0 <= gene <= 1.0 for gene in genome)


def test_next_generation_defaults_to_uniform_crossover():
    """With no strategy passed, children mix parents gene-by-gene."""
    random.seed(3)
    scored = [(1.0, [1.0] * 40), (2.0, [2.0] * 40)]
    genomes = evolution.next_generation(
        scored, population_size=4,
        mutation=StaticMutation(rate=0.0, reset_rate=0.0),
        elite_count=0, tournament_k=1,
    )
    assert all(
        gene in (1.0, 2.0) for genome in genomes for gene in genome
    )


def test_perturb_returns_new_list_and_leaves_input_untouched():
    genome = [0.5] * 30
    result = evolution.perturb(genome, mutation_rate=0.15, sigma=0.4, reset_rate=0.02)
    assert result is not genome
    assert len(result) == 30
    assert genome == [0.5] * 30


def test_perturb_with_zero_rates_is_identity():
    genome = [0.5] * 30
    assert evolution.perturb(genome, mutation_rate=0.0, sigma=0.4, reset_rate=0.0) == genome


def test_perturb_with_full_rate_changes_genes():
    random.seed(7)
    genome = [0.5] * 30
    assert evolution.perturb(genome, mutation_rate=1.0, sigma=0.4, reset_rate=0.0) != genome


def test_tournament_of_everyone_returns_the_best():
    scored = [(float(i), [float(i)] * 3) for i in range(6)]
    assert evolution.tournament_select(scored, k=6) == [5.0, 5.0, 5.0]


def test_next_generation_size_and_genome_lengths():
    random.seed(11)
    scored = [(float(i), evolution.random_genome(20)) for i in range(8)]
    genomes = evolution.next_generation(
        scored, population_size=8, mutation=StaticMutation(),
        elite_count=2, tournament_k=3,
    )
    assert len(genomes) == 8
    assert all(len(genome) == 20 for genome in genomes)


def test_next_generation_preserves_elites_unchanged():
    """The top elite_count genomes pass through exactly, as copies."""
    random.seed(11)
    scored = [(float(i), evolution.random_genome(20)) for i in range(8)]
    best = scored[-1][1]
    second = scored[-2][1]

    genomes = evolution.next_generation(
        scored, population_size=8, mutation=StaticMutation(),
        elite_count=2, tournament_k=3,
    )

    assert genomes[0] == best and genomes[0] is not best
    assert genomes[1] == second and genomes[1] is not second
