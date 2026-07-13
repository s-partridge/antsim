"""
Mutation strategies: how mutation strength is controlled over generations.

A MutationStrategy owns the mutation step of breeding and, with it, the
genome layout: a strategy may prepend extra genes of its own (such as a
self-adapted sigma) that the brain never sees. Population strips them
via brain_genes() before building brains, so every strategy composes
with every brain architecture.

Selected by config.MUTATION_STRATEGY, independently of the organism.
Exactly one strategy is active at a time — annealing and self-adaptation
both steer the same quantity (mutation size), and two controllers on
one knob would fight each other.

The MUTATION_STRATEGIES registry maps names to *classes*, not shared
instances: strategies may carry per-lineage state (annealing tracks
stagnation), so each Population constructs its own.

Classes:
    MutationStrategy: ABC owning mutation and genome layout
    StaticMutation: Fixed sigma from config (the original behavior)
    AnnealedMutation: Sigma shrinks after fitness records, grows with
                      stagnation, and bursts after a long stall
    SelfAdaptiveMutation: Each genome carries its own sigma gene,
                          tuned by selection itself

Registry:
    MUTATION_STRATEGIES: Name -> strategy class
"""

import math
import random
from abc import ABC, abstractmethod

from antsim import config, evolution


class MutationStrategy(ABC):
    """
    Abstract base class for mutation strategies.

    Beyond mutating child genomes, a strategy defines the genome
    layout: extra_gene_count genes of its own are prepended before the
    brain's genes. Strategies that add genes change the total genome
    length, so switching to or from them invalidates existing saves
    (the persistence length guard handles this gracefully).
    """

    @property
    def extra_gene_count(self) -> int:
        """Number of strategy-owned genes prepended to the genome."""
        return 0

    def random_genome(self, brain_gene_count: int) -> list[float]:
        """
        Create a random genome in this strategy's layout.

        :param brain_gene_count: Genes the brain architecture needs
        :type brain_gene_count: int
        :returns: Strategy genes followed by random brain genes
        :rtype: list[float]
        """
        return evolution.random_genome(brain_gene_count)

    def brain_genes(self, genome: list[float]) -> list[float]:
        """
        Strip strategy-owned genes, leaving what the brain consumes.

        :param genome: A full genome in this strategy's layout
        :type genome: list[float]
        :returns: The brain's slice of the genome
        :rtype: list[float]
        """
        return genome

    @abstractmethod
    def mutate(self, genome: list[float]) -> list[float]:
        """
        Mutate a child genome after crossover.

        :param genome: The child genome (full layout, input not modified)
        :type genome: list[float]
        :returns: A new mutated genome
        :rtype: list[float]
        """

    def observe_generation(self, history: list[tuple[float, float]]) -> None:
        """
        See the fitness history after a generation completes.

        Called by Population after every generation (and once on
        initialize when resuming), so stateful strategies stay
        restart-stable by deriving their state from history alone.
        Default is a no-op.

        :param history: Per-generation (best, avg) pairs, oldest first
        :type history: list[tuple[float, float]]
        """


class StaticMutation(MutationStrategy):
    """Fixed mutation size straight from config — the original behavior."""

    def mutate(self, genome: list[float]) -> list[float]:
        return evolution.perturb(
            genome,
            config.MUTATION_RATE,
            config.MUTATION_SIGMA,
            config.RESET_RATE,
        )


class AnnealedMutation(MutationStrategy):
    """
    Stagnation-triggered annealing of the mutation size.

    Sigma is config.MUTATION_SIGMA scaled by a factor derived from how
    long the best-ever fitness has been stuck: right after a new record
    the factor is ANNEAL_MIN_FACTOR (polish what works), it grows
    linearly back to 1.0 as generations pass without a record, and once
    the stall reaches ANNEAL_WINDOW generations it jumps to
    ANNEAL_BURST_FACTOR (a hypermutation burst to escape the plateau).

    The factor is recomputed from history every generation, so it
    survives restarts without needing to be saved.
    """

    def __init__(self) -> None:
        self._factor = 1.0

    @property
    def sigma_factor(self) -> float:
        """The current multiplier applied to MUTATION_SIGMA."""
        return self._factor

    def mutate(self, genome: list[float]) -> list[float]:
        return evolution.perturb(
            genome,
            config.MUTATION_RATE,
            config.MUTATION_SIGMA * self._factor,
            config.RESET_RATE,
        )

    def observe_generation(self, history: list[tuple[float, float]]) -> None:
        if not history:
            self._factor = 1.0
            return

        stall = self._generations_since_record(history)
        if stall >= config.ANNEAL_WINDOW:
            self._factor = config.ANNEAL_BURST_FACTOR
        else:
            span = 1.0 - config.ANNEAL_MIN_FACTOR
            self._factor = (
                config.ANNEAL_MIN_FACTOR + span * stall / config.ANNEAL_WINDOW
            )

    @staticmethod
    def _generations_since_record(history: list[tuple[float, float]]) -> int:
        """
        Count generations since the best-ever fitness last improved.

        :param history: Per-generation (best, avg) pairs, oldest first
        :type history: list[tuple[float, float]]
        :returns: 0 if the newest generation set a record
        :rtype: int
        """
        best_series = [best for best, _ in history]
        record = max(best_series)
        last_record_index = max(
            i for i, best in enumerate(best_series) if best == record
        )
        return len(best_series) - 1 - last_record_index


class SelfAdaptiveMutation(MutationStrategy):
    """
    Evolution-strategies style self-adaptation: the genome's first gene
    is its own mutation sigma.

    When breeding, the child's sigma gene is first perturbed
    log-normally (sigma *= exp(SELF_ADAPT_TAU * N(0, 1))) and clamped
    to [SIGMA_FLOOR, SIGMA_CEIL], then used to perturb the brain genes.
    Selection tunes sigma for free: genomes carrying good sigmas breed
    better children and propagate them. The floor guards against the
    classic collapse-to-zero failure in small elitist populations.

    Adds one gene, so switching to or from this strategy changes genome
    length and starts the lineage fresh.
    """

    @property
    def extra_gene_count(self) -> int:
        return 1

    def random_genome(self, brain_gene_count: int) -> list[float]:
        return [config.MUTATION_SIGMA] + evolution.random_genome(brain_gene_count)

    def brain_genes(self, genome: list[float]) -> list[float]:
        return genome[1:]

    def mutate(self, genome: list[float]) -> list[float]:
        sigma = genome[0] * math.exp(config.SELF_ADAPT_TAU * random.gauss(0.0, 1.0))
        sigma = min(max(sigma, config.SIGMA_FLOOR), config.SIGMA_CEIL)
        brain = evolution.perturb(
            genome[1:],
            config.MUTATION_RATE,
            sigma,
            config.RESET_RATE,
        )
        return [sigma] + brain


# Classes, not instances — see the module docstring.
MUTATION_STRATEGIES: dict[str, type[MutationStrategy]] = {
    "static": StaticMutation,
    "annealed": AnnealedMutation,
    "self_adaptive": SelfAdaptiveMutation,
}
