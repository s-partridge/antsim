"""
Genetic-algorithm operators over flat float genomes.

Genomes are plain lists of floats (see brain.py). These functions are
pure and stateless: the World hands in scored genomes at the end of a
generation and gets back a fresh population.

Functions:
    random_genome: Uniform-random genome
    tournament_select: Pick a parent via k-tournament
    crossover: Uniform crossover of two parents
    mutate: Per-gene gaussian perturbation and occasional reset
    next_generation: Full breeding pipeline (elitism + tournament + crossover + mutation)
"""

import random

from antsim import config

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


def crossover(a: list[float], b: list[float]) -> list[float]:
    """
    Uniform crossover: each gene is taken from either parent with equal odds.

    :param a: First parent genome
    :type a: list[float]
    :param b: Second parent genome
    :type b: list[float]
    :returns: A new child genome
    :rtype: list[float]
    """
    return [ga if random.random() < 0.5 else gb for ga, gb in zip(a, b)]


def mutate(genome: list[float]) -> list[float]:
    """
    Mutate a genome gene-by-gene.

    Each gene is fully re-randomized with probability RESET_RATE,
    otherwise perturbed with gaussian noise with probability
    MUTATION_RATE, otherwise left unchanged.

    :param genome: The genome to mutate
    :type genome: list[float]
    :returns: A new mutated genome (input is not modified)
    :rtype: list[float]
    """
    result = []
    for gene in genome:
        roll = random.random()
        if roll < config.RESET_RATE:
            gene = random.uniform(-1.0, 1.0)
        elif roll < config.RESET_RATE + config.MUTATION_RATE:
            gene += random.gauss(0.0, config.MUTATION_SIGMA)
        result.append(gene)
    return result


def next_generation(scored: list[Scored], population_size: int) -> list[list[float]]:
    """
    Breed a full new population from a scored one.

    The top ELITE_COUNT genomes are copied through unchanged. The rest
    of the population is produced by tournament-selecting two parents,
    crossing them over, and mutating the child.

    :param scored: (fitness, genome) pairs for the finished generation
    :type scored: list[Scored]
    :param population_size: Number of genomes to produce
    :type population_size: int
    :returns: Genomes for the next generation
    :rtype: list[list[float]]
    """
    ranked = sorted(scored, key=_fitness_of, reverse=True)

    genomes = [list(genome) for _, genome in ranked[:config.ELITE_COUNT]]
    while len(genomes) < population_size:
        parent_a = tournament_select(scored, config.TOURNAMENT_K)
        parent_b = tournament_select(scored, config.TOURNAMENT_K)
        genomes.append(mutate(crossover(parent_a, parent_b)))
    return genomes
