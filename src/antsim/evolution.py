"""
Genetic-algorithm operators over flat float genomes.

Genomes are plain lists of floats (see brain.py). These functions are
pure and stateless: the World hands in scored genomes at the end of a
generation and gets back a fresh population.

How much mutation to apply is a policy decision owned by the active
MutationStrategy (mutation.py); how parents recombine is owned by the
active CrossoverStrategy (crossover.py). This module provides the
mechanical operators and the pipeline that composes them.

Functions:
    random_genome: Uniform-random genome
    tournament_select: Pick a parent via k-tournament
    perturb: Per-gene gaussian perturbation and occasional reset
    next_generation: Full breeding pipeline (elitism + tournament +
                     strategy-owned crossover and mutation)
"""

import random
from typing import TYPE_CHECKING

from antsim.crossover import CrossoverStrategy, Segment, UniformCrossover

if TYPE_CHECKING:
    from antsim.mutation import MutationStrategy

# A genome paired with the fitness it earned last generation.
Scored = tuple[float, list[float]]


def _fitness_of(entry: Scored) -> float:
    """
    Selection/sorting key: the fitness half of a (fitness, genome) pair.

    :param entry: A scored genome
    :type entry: Scored
    :returns: The entry's fitness
    :rtype: float
    """
    return entry[0]


def random_genome(length: int) -> list[float]:
    """
    Create a uniform-random genome in [-1, 1].

    :param length: Number of genes
    :type length: int
    :returns: A new random genome
    :rtype: list[float]
    """
    return [random.uniform(-1.0, 1.0) for _ in range(length)]


def tournament_select(scored: list[Scored], k: int) -> list[float]:
    """
    Select a parent genome via k-tournament.

    Samples k entries at random and returns the genome with the highest
    fitness among them.

    :param scored: (fitness, genome) pairs for the whole population
    :type scored: list[Scored]
    :param k: Tournament size
    :type k: int
    :returns: The winning genome (not copied — callers must not mutate)
    :rtype: list[float]
    """
    contenders = random.sample(scored, min(k, len(scored)))
    return max(contenders, key=_fitness_of)[1]


def perturb(
    genome: list[float],
    mutation_rate: float,
    sigma: float,
    reset_rate: float,
) -> list[float]:
    """
    Mutate a genome gene-by-gene with explicit parameters.

    Each gene is fully re-randomized with probability reset_rate,
    otherwise perturbed with gaussian noise of the given sigma with
    probability mutation_rate, otherwise left unchanged.

    :param genome: The genome to mutate
    :type genome: list[float]
    :param mutation_rate: Per-gene chance of gaussian perturbation
    :type mutation_rate: float
    :param sigma: Standard deviation of the perturbation
    :type sigma: float
    :param reset_rate: Per-gene chance of full re-randomization
    :type reset_rate: float
    :returns: A new mutated genome (input is not modified)
    :rtype: list[float]
    """
    result = []
    for gene in genome:
        roll = random.random()
        if roll < reset_rate:
            gene = random.uniform(-1.0, 1.0)
        elif roll < reset_rate + mutation_rate:
            gene += random.gauss(0.0, sigma)
        result.append(gene)
    return result


def next_generation(
    scored: list[Scored],
    population_size: int,
    mutation: "MutationStrategy",
    elite_count: int,
    tournament_k: int,
    crossover: CrossoverStrategy | None = None,
    segments: list[Segment] | None = None,
) -> list[list[float]]:
    """
    Breed a full new population from a scored one.

    The top elite_count genomes are copied through unchanged. The rest
    of the population is produced by tournament-selecting two parents,
    recombining them via the crossover strategy, and handing the child
    to the mutation strategy.

    :param scored: (fitness, genome) pairs for the finished generation
    :type scored: list[Scored]
    :param population_size: Number of genomes to produce
    :type population_size: int
    :param mutation: The active mutation strategy
    :type mutation: MutationStrategy
    :param elite_count: Top genomes copied unchanged into the result
    :type elite_count: int
    :param tournament_k: Tournament size for parent selection
    :type tournament_k: int
    :param crossover: The active crossover strategy; None means uniform
    :type crossover: CrossoverStrategy or None
    :param segments: Full-genome segment map for structure-aware
                     crossover; None means one undivided segment
    :type segments: list[Segment] or None
    :returns: Genomes for the next generation
    :rtype: list[list[float]]
    """
    if crossover is None:
        crossover = UniformCrossover()
    if segments is None:
        segments = [("genome", list(range(len(scored[0][1]))))]

    ranked = sorted(scored, key=_fitness_of, reverse=True)

    genomes = [list(genome) for _, genome in ranked[:elite_count]]
    while len(genomes) < population_size:
        parent_a = tournament_select(scored, tournament_k)
        parent_b = tournament_select(scored, tournament_k)
        child = crossover.cross(parent_a, parent_b, segments)
        genomes.append(mutation.mutate(child))
    return genomes
