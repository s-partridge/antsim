"""
The evolving population: genomes, trials, scoring, and breeding.

Population owns everything about a lineage that isn't spatial: the
current generation's genomes, fitness accumulation across trials,
generation statistics and history, breeding via the evolution module,
and save/load through an injected LineageStore. The World drives it
with per-trial fitness numbers and spawns whatever genomes it hands
back — the two never share more than that.

Fully parameterized: everything a Population needs arrives through its
constructor, so several populations with different sizes, trial counts,
or selection pressure can coexist. Config is read once, at assembly
(see game_mode.py), never here.

Classes:
    Population: Genomes, trial scoring, breeding, and persistence
                for one species' lineage
"""

from antsim import evolution
from antsim.brain import Brain, BrainBatch
from antsim.crossover import population_segments
from antsim.persistence import LineageStore
from antsim.species import Species


class Population:
    """
    The evolving lineage of one species.

    Each generation runs trials_per_generation trials; a genome's
    fitness is its average across them. When the last trial is banked,
    the population breeds, advances the generation counter, logs and
    saves, and hands the new genomes back for spawning.

    The mutation strategy comes from the species definition, but is
    instantiated here: strategies carry per-lineage state, so each
    Population owns a private instance.

    Ordering contract: the fitness list passed to record_trial() must
    be index-aligned with the genomes returned by initialize() /
    record_trial() — fitness[i] scores genomes[i]. The World preserves
    this by spawning creatures in genome order (see the matching
    warning in world.py).

    Instance Variables
    ==================

    :ivar species: The archetype this lineage belongs to
    :ivar trials_per_generation: Trials each generation runs
    :ivar generation: Completed-generation counter
    :ivar trial: Current trial number, 1-based
    :ivar last_best: Best averaged fitness of the last finished generation
    :ivar last_avg: Mean averaged fitness of the last finished generation
    :ivar history: Per-generation (best, avg) pairs, oldest first,
                   rebuilt from the fitness CSV on initialize()
    """

    def __init__(
        self,
        species: Species,
        store: LineageStore,
        *,
        size: int,
        trials_per_generation: int,
        elite_count: int,
        tournament_k: int,
    ) -> None:
        """
        Initialize an empty population for a species.

        No I/O happens here — call initialize() to load or create
        genomes.

        :param species: The archetype to evolve; its mutation strategy
                        also defines the genome layout (it may own
                        extra genes the brain never sees)
        :type species: Species
        :param store: Persistence for save slots and fitness logs
        :type store: LineageStore
        :param size: Number of genomes per generation
        :type size: int
        :param trials_per_generation: Trials averaged into each
                                      genome's fitness
        :type trials_per_generation: int
        :param elite_count: Top genomes copied unchanged when breeding
        :type elite_count: int
        :param tournament_k: Tournament size for parent selection
        :type tournament_k: int
        """
        self.species = species
        self.trials_per_generation = trials_per_generation
        self._store = store
        self._size = size
        self._elite_count = elite_count
        self._tournament_k = tournament_k
        self._mutation = species.mutation()
        # The full-genome segment map for structure-aware crossover:
        # the mutation strategy's genes lead, the brain's modules
        # follow. Static for the lineage's lifetime, so built once.
        self._segments = population_segments(
            species.genome_segments, self._mutation.extra_gene_count
        )
        self.generation = 0
        self.trial = 1
        self.last_best = 0.0
        self.last_avg = 0.0
        self.history: list[tuple[float, float]] = []
        self._genomes: list[list[float]] = []
        self._trial_fitness: list[float] = []
        self._trial_pellet_rate = 0.0

    @property
    def genome_length(self) -> int:
        """
        Total genome length: the brain's genes plus any genes the
        mutation strategy prepends. This is the length persistence
        validates, so changing either the species' brain topology or
        its gene-carrying strategy invalidates old saves.
        """
        return self.species.genome_length + self._mutation.extra_gene_count

    def build_brain(self, genome: list[float]) -> Brain:
        """
        Construct a fresh brain from a full genome.

        Strips the mutation strategy's genes first — brains only ever
        see their own slice of the genome.

        :param genome: A full genome in the active layout
        :type genome: list[float]
        :returns: A new brain instance for one creature lifetime
        :rtype: Brain
        """
        return self.species.build_brain(self._mutation.brain_genes(genome))

    def build_brains(self, genomes: list[list[float]]) -> BrainBatch:
        """
        Construct a brain batch for a whole generation at once.

        Strips the mutation strategy's genes from each genome first,
        exactly as build_brain does for one.

        :param genomes: Full genomes in the active layout, spawn order
        :type genomes: list[list[float]]
        :returns: A batch that thinks for the whole population
        :rtype: BrainBatch
        """
        return self.species.build_brains(
            [self._mutation.brain_genes(genome) for genome in genomes]
        )

    def initialize(self) -> list[list[float]]:
        """
        Load the lineage from disk or create generation 0.

        Resumes from the species' save file if a usable one exists
        (rebuilding graph history from the fitness CSV); otherwise
        starts with random genomes. If the population size changed
        since the save, the loaded population is topped up with random
        genomes or trimmed to fit.

        :returns: The genomes to spawn, in scoring order
        :rtype: list[list[float]]
        """
        loaded = self._store.load_population(
            self.genome_length, self.species.name
        )
        if loaded is not None:
            self.generation, genomes = loaded
            self.history = self._store.load_fitness_history(
                self.species.name, self.generation
            )
            genomes = genomes[:self._size]
            while len(genomes) < self._size:
                genomes.append(
                    self._mutation.random_genome(self.species.genome_length)
                )
        else:
            genomes = [
                self._mutation.random_genome(self.species.genome_length)
                for _ in range(self._size)
            ]

        # Let a stateful strategy (e.g. annealing) rebuild its state
        # from the resumed history so restarts don't reset it.
        self._mutation.observe_generation(self.history)

        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)

        # Write the slot immediately rather than waiting for the first
        # generation end: a lineage resumed from the legacy shared file
        # migrates to its per-species slot at startup, and a fresh
        # lineage is resumable before its first generation completes.
        self._store.save_population(
            self.species.name,
            self.generation,
            genomes,
            self.last_best,
            self.last_avg,
        )

        return genomes

    def record_trial(
        self, trial_fitnesses: list[float], pellet_rate: float = 0.0
    ) -> list[list[float]]:
        """
        Bank one trial's scores and return the genomes to spawn next.

        While trials remain in the generation, returns the same genomes
        for a fresh trial. After the last trial, finishes the
        generation — statistics, logging, breeding, saving — and
        returns the newly bred genomes.

        :param trial_fitnesses: Per-genome fitness for the finished
                                trial, index-aligned with the current
                                genomes
        :type trial_fitnesses: list[float]
        :param pellet_rate: The trial's mean pellets per creature per
                            second — logged as a policy-independent
                            yardstick, never used for selection
        :type pellet_rate: float
        :returns: The genomes to spawn, in scoring order
        :rtype: list[list[float]]
        """
        for i, fitness in enumerate(trial_fitnesses):
            self._trial_fitness[i] += fitness
        self._trial_pellet_rate += pellet_rate

        if self.trial < self.trials_per_generation:
            self.trial += 1
            return self._genomes

        return self._finish_generation()

    def _finish_generation(self) -> list[list[float]]:
        """
        Average trial fitness, record stats, breed, and save.

        :returns: The next generation's genomes
        :rtype: list[list[float]]
        """
        trials = self.trials_per_generation
        fitnesses = [total / trials for total in self._trial_fitness]
        scored = list(zip(fitnesses, self._genomes))

        self.last_best = max(fitnesses)
        self.last_avg = sum(fitnesses) / len(fitnesses)
        self.history.append((self.last_best, self.last_avg))
        self._mutation.observe_generation(self.history)

        self._store.append_fitness_entry(
            self.species.name,
            self.generation,
            self.last_best,
            self.last_avg,
            pellets_avg=self._trial_pellet_rate / trials,
        )

        genomes = evolution.next_generation(
            scored,
            self._size,
            self._mutation,
            elite_count=self._elite_count,
            tournament_k=self._tournament_k,
            crossover=self.species.crossover,
            segments=self._segments,
        )
        self.generation += 1
        self.trial = 1
        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)
        self._trial_pellet_rate = 0.0

        self._store.save_population(
            self.species.name,
            self.generation,
            genomes,
            self.last_best,
            self.last_avg,
        )

        return genomes
