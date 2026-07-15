"""
Crossover strategies: how two parent genomes recombine into a child.

A CrossoverStrategy owns the recombination step of breeding, as a
species axis parallel to mutation (the crossover field in species.py).
Strategies are stateless — one instance is shared by everything that
breeds the species — and operate on flat float genomes, so any strategy
composes with any brain architecture.

Structure-aware strategies work from a segment map: named groups of
gene indices published by the brain spec (BrainSpec.genome_segments),
one group per co-adapted module — an MLP layer, an RNN's recurrent
weights, a set brain's encoder. Uniform crossover recombines gene by
gene and ignores the map entirely; modular crossover splits within
each module so co-adapted blocks travel mostly intact.

Genes owned by the mutation strategy (a self-adapted sigma) are not
the brain spec's to describe; population_segments() prepends them to
a brain's map as their own segment.

Classes:
    CrossoverStrategy: ABC for recombination strategies
    UniformCrossover: Per-gene 50/50 pick (the original behavior)
    SBXCrossover: Simulated Binary Crossover — per-gene blending
    ModularCrossover: Single-point splits within each module

Functions:
    population_segments: Prepend mutation-owned genes to a segment map
"""

import random
from abc import ABC, abstractmethod

# A named group of gene indices forming one co-adapted module. Indices
# need not be contiguous (an RNN's recurrent weights are strided
# through its hidden block) but must never overlap between segments.
Segment = tuple[str, list[int]]


def population_segments(
    brain_segments: list[Segment], extra_gene_count: int
) -> list[Segment]:
    """
    Build the full-genome segment map Population breeds with.

    The mutation strategy's prepended genes become their own leading
    segment; every brain segment shifts right to make room.

    :param brain_segments: The brain spec's segment map
    :type brain_segments: list[Segment]
    :param extra_gene_count: Genes the mutation strategy prepends
    :type extra_gene_count: int
    :returns: Segment map covering the full population genome
    :rtype: list[Segment]
    """
    segments: list[Segment] = []
    if extra_gene_count:
        segments.append(("mutation", list(range(extra_gene_count))))
    segments.extend(
        (name, [extra_gene_count + i for i in indices])
        for name, indices in brain_segments
    )
    return segments


class CrossoverStrategy(ABC):
    """
    Abstract base class for crossover strategies.

    Implementations must be stateless: parameters set in __init__ only.
    """

    @abstractmethod
    def cross(
        self, a: list[float], b: list[float], segments: list[Segment]
    ) -> list[float]:
        """
        Recombine two parents into one child genome.

        :param a: First parent genome
        :type a: list[float]
        :param b: Second parent genome (same length)
        :type b: list[float]
        :param segments: Segment map for the full genome; strategies
                         that don't use structure ignore it
        :type segments: list[Segment]
        :returns: A new child genome (parents are not modified)
        :rtype: list[float]
        """


class UniformCrossover(CrossoverStrategy):
    """
    Uniform crossover: each gene from either parent with equal odds.

    The original behavior and the default. Maximally mixing — and
    therefore maximally destructive to co-adapted gene blocks, which is
    what the structure-aware strategies exist to avoid.
    """

    def cross(
        self, a: list[float], b: list[float], segments: list[Segment]
    ) -> list[float]:
        return [ga if random.random() < 0.5 else gb for ga, gb in zip(a, b)]


class SBXCrossover(CrossoverStrategy):
    """
    Simulated Binary Crossover (Deb & Agrawal, 1995).

    A per-gene *blend*, not a split: each child gene is spread around
    the two parent values with a polynomial distribution shaped to
    mimic what single-point crossover does to bit strings. Children
    stay near their parents when the parents agree and explore between
    (and slightly beyond) them when they differ.

    eta is the distribution index: higher values concentrate children
    ever closer to the parents; lower values explore more widely.
    """

    def __init__(self, eta: float = 15.0) -> None:
        """
        Initialize the strategy.

        :param eta: Distribution index; higher = children hug parents
        :type eta: float
        """
        self._eta = eta

    def cross(
        self, a: list[float], b: list[float], segments: list[Segment]
    ) -> list[float]:
        child = []
        for ga, gb in zip(a, b):
            low, high = self.blend_pair(ga, gb)
            child.append(low if random.random() < 0.5 else high)
        return child

    def blend_pair(self, ga: float, gb: float) -> tuple[float, float]:
        """
        The symmetric child pair SBX produces for one gene.

        The pair always sums to the parents' sum — blending moves the
        two children apart or together around the parents' midpoint,
        never off it. Public so tests can pin that invariant.

        :param ga: First parent's gene
        :type ga: float
        :param gb: Second parent's gene
        :type gb: float
        :returns: The two child values
        :rtype: tuple[float, float]
        """
        u = random.random()
        if u <= 0.5:
            beta = (2.0 * u) ** (1.0 / (self._eta + 1.0))
        else:
            beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self._eta + 1.0))
        return (
            0.5 * ((1.0 + beta) * ga + (1.0 - beta) * gb),
            0.5 * ((1.0 - beta) * ga + (1.0 + beta) * gb),
        )


class ModularCrossover(CrossoverStrategy):
    """
    Structure-aligned crossover: one single-point split per module.

    Each segment of the map recombines independently: a random parent
    leads, a split point falls somewhere inside the segment, and the
    child takes the leader's genes before it and the other parent's
    after. Co-adapted blocks therefore travel in large runs instead of
    being shredded gene-by-gene.

    Two rates soften the scheme's edges. whole_module_rate is the
    chance a segment skips its split and copies entirely from one
    parent — whole working modules recombining as units.
    genome_split_rate is the chance the child is instead built with a
    single split across the entire genome, ignoring module boundaries,
    keeping rare large-scale recombination in the mix.

    One-gene segments (a self-adapted sigma) can't split and always
    copy whole from a random parent.
    """

    def __init__(
        self,
        whole_module_rate: float = 0.2,
        genome_split_rate: float = 0.05,
    ) -> None:
        """
        Initialize the strategy.

        :param whole_module_rate: Per-segment chance of copying the
                                  whole module from one parent
        :type whole_module_rate: float
        :param genome_split_rate: Chance of one genome-wide split
                                  instead of per-module splits
        :type genome_split_rate: float
        """
        self._whole_module_rate = whole_module_rate
        self._genome_split_rate = genome_split_rate

    def cross(
        self, a: list[float], b: list[float], segments: list[Segment]
    ) -> list[float]:
        if random.random() < self._genome_split_rate:
            return self._single_point(a, b, list(range(len(a))))

        # Genes outside every segment (there shouldn't be any, but the
        # map isn't required to be exhaustive) inherit from parent a.
        child = list(a)
        for _name, indices in segments:
            lead, trail = (a, b) if random.random() < 0.5 else (b, a)
            if len(indices) < 2 or random.random() < self._whole_module_rate:
                for i in indices:
                    child[i] = lead[i]
                continue
            split = random.randint(1, len(indices) - 1)
            for i in indices[:split]:
                child[i] = lead[i]
            for i in indices[split:]:
                child[i] = trail[i]
        return child

    @staticmethod
    def _single_point(
        a: list[float], b: list[float], indices: list[int]
    ) -> list[float]:
        """
        One split across the given indices, random parent leading.

        :param a: First parent genome
        :type a: list[float]
        :param b: Second parent genome
        :type b: list[float]
        :param indices: The gene indices to recombine across, in order
        :type indices: list[int]
        :returns: A new child genome
        :rtype: list[float]
        """
        lead, trail = (a, b) if random.random() < 0.5 else (b, a)
        child = list(lead)
        split = random.randint(1, len(indices) - 1)
        for i in indices[split:]:
            child[i] = trail[i]
        return child
