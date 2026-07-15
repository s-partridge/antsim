"""
Mutation strategies: how mutation strength is controlled over generations.

A MutationStrategy owns the mutation step of breeding and, with it, the
genome layout: a strategy may prepend extra genes of its own (such as a
self-adapted sigma) that the brain never sees. Population strips them
via brain_genes() before building brains, so every strategy composes
with every brain architecture.

Each species names its strategy factory in its definition (the mutation
field in species.py). Exactly one strategy is active per lineage —
annealing and self-adaptation both steer the same quantity (mutation
size), and two controllers on one knob would fight each other.

Strategies are fully parameterized through their constructors; the
defaults below are the standard tuning. A species that wants different
numbers bakes them into its definition (functools.partial around a
strategy class is a zero-argument factory).

Classes:
    MutationStrategy: ABC owning mutation and genome layout
    StaticMutation: Fixed sigma (the original behavior)
    AnnealedMutation: Sigma shrinks after fitness records, grows with
                      stagnation, and bursts after a long stall
    SelfAdaptiveMutation: Each genome carries its own sigma gene,
                          tuned by selection itself
"""

import math
import random
from abc import ABC, abstractmethod

from antsim import evolution

# Standard tuning, shared by the strategies as constructor defaults.
# Deliberately gentle: the original values (0.15 / 0.4 / 0.02) made
# generation-to-generation behavior erratic across every archetype.
DEFAULT_MUTATION_RATE = 0.04   # per-gene chance of gaussian perturbation
DEFAULT_MUTATION_SIGMA = 0.1   # stddev of gaussian perturbation
DEFAULT_RESET_RATE = 0.005     # per-gene chance of full re-randomization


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
    """Fixed mutation size — the original behavior."""

    def __init__(
        self,
        rate: float = DEFAULT_MUTATION_RATE,
        sigma: float = DEFAULT_MUTATION_SIGMA,
        reset_rate: float = DEFAULT_RESET_RATE,
    ) -> None:
        """
        Initialize the strategy.

        :param rate: Per-gene chance of gaussian perturbation
        :type rate: float
        :param sigma: Stddev of the gaussian perturbation
        :type sigma: float
        :param reset_rate: Per-gene chance of full re-randomization
        :type reset_rate: float
        """
        self._rate = rate
        self._sigma = sigma
        self._reset_rate = reset_rate

    def mutate(self, genome: list[float]) -> list[float]:
        return evolution.perturb(genome, self._rate, self._sigma, self._reset_rate)


class AnnealedMutation(MutationStrategy):
    """
    Stagnation-triggered annealing of the mutation size.

    Sigma is the base sigma scaled by a factor derived from how long
    the best-ever fitness has been stuck: right after a new record the
    factor is min_factor (polish what works), it grows linearly back to
    1.0 as generations pass without a record, and once the stall
    reaches window generations it jumps to burst_factor (a
    hypermutation burst to escape the plateau).

    The factor is recomputed from history every generation, so it
    survives restarts without needing to be saved.
    """

    def __init__(
        self,
        rate: float = DEFAULT_MUTATION_RATE,
        sigma: float = DEFAULT_MUTATION_SIGMA,
        reset_rate: float = DEFAULT_RESET_RATE,
        window: int = 15,
        min_factor: float = 0.25,
        burst_factor: float = 3.0,
    ) -> None:
        """
        Initialize the strategy.

        :param rate: Per-gene chance of gaussian perturbation
        :type rate: float
        :param sigma: Base stddev the anneal factor scales
        :type sigma: float
        :param reset_rate: Per-gene chance of full re-randomization
        :type reset_rate: float
        :param window: Stalled generations before a burst
        :type window: int
        :param min_factor: Sigma factor right after a new record
        :type min_factor: float
        :param burst_factor: Sigma factor once fully stalled
        :type burst_factor: float
        """
        self._rate = rate
        self._sigma = sigma
        self._reset_rate = reset_rate
        self._window = window
        self._min_factor = min_factor
        self._burst_factor = burst_factor
        self._factor = 1.0

    @property
    def sigma_factor(self) -> float:
        """The current multiplier applied to the base sigma."""
        return self._factor

    def mutate(self, genome: list[float]) -> list[float]:
        return evolution.perturb(
            genome, self._rate, self._sigma * self._factor, self._reset_rate
        )

    def observe_generation(self, history: list[tuple[float, float]]) -> None:
        if not history:
            self._factor = 1.0
            return

        stall = self._generations_since_record(history)
        if stall >= self._window:
            self._factor = self._burst_factor
        else:
            span = 1.0 - self._min_factor
            self._factor = self._min_factor + span * stall / self._window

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
    log-normally (sigma *= exp(tau * N(0, 1))) and clamped to
    [floor, ceil], then used to perturb the brain genes. Selection
    tunes sigma for free: genomes carrying good sigmas breed better
    children and propagate them. The floor guards against the classic
    collapse-to-zero failure in small elitist populations.

    Adds one gene, so switching to or from this strategy changes genome
    length and starts the lineage fresh.
    """

    def __init__(
        self,
        rate: float = DEFAULT_MUTATION_RATE,
        reset_rate: float = DEFAULT_RESET_RATE,
        sigma: float = DEFAULT_MUTATION_SIGMA,
        tau: float = 0.2,
        floor: float = 0.02,
        ceil: float = 1.0,
    ) -> None:
        """
        Initialize the strategy.

        :param rate: Per-gene chance of gaussian perturbation
        :type rate: float
        :param reset_rate: Per-gene chance of full re-randomization
        :type reset_rate: float
        :param sigma: The same knob as the other strategies, operating
                      differently here: it seeds each fresh genome's
                      sigma gene rather than acting as a constant —
                      selection tunes it from there
        :type sigma: float
        :param tau: Log-normal step size for the sigma gene
        :type tau: float
        :param floor: Collapse guard for the self-adapted sigma
        :type floor: float
        :param ceil: Runaway guard for the self-adapted sigma
        :type ceil: float
        """
        self._rate = rate
        self._reset_rate = reset_rate
        self._sigma = sigma  # birth value of the gene, not a constant
        self._tau = tau
        self._floor = floor
        self._ceil = ceil

    @property
    def extra_gene_count(self) -> int:
        return 1

    def random_genome(self, brain_gene_count: int) -> list[float]:
        return [self._sigma] + evolution.random_genome(brain_gene_count)

    def brain_genes(self, genome: list[float]) -> list[float]:
        return genome[1:]

    def mutate(self, genome: list[float]) -> list[float]:
        sigma = genome[0] * math.exp(self._tau * random.gauss(0.0, 1.0))
        sigma = min(max(sigma, self._floor), self._ceil)
        brain = evolution.perturb(genome[1:], self._rate, sigma, self._reset_rate)
        return [sigma] + brain
