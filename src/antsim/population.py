"""
The evolving population: genomes, trials, scoring, and breeding.

Population owns everything about a lineage that isn't spatial: the
current generation's genomes, fitness accumulation across trials,
generation statistics and history, breeding via the evolution module,
and save/load through persistence. The World drives it with per-trial
fitness numbers and spawns whatever genomes it hands back — the two
never share more than that.

Classes:
    Population: Genomes, trial scoring, breeding, and persistence
                for one species' lineage
"""

from antsim import config, evolution, persistence
from antsim.brain import Brain
from antsim.species import Species


class Population:
    """
    The evolving lineage of one species.

    Each generation runs TRIALS_PER_GENERATION trials; a genome's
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
    :ivar generation: Completed-generation counter
    :ivar trial: Current trial number, 1-based
    :ivar last_best: Best averaged fitness of the last finished generation
    :ivar last_avg: Mean averaged fitness of the last finished generation
    :ivar history: Per-generation (best, avg) pairs, oldest first,
                   rebuilt from the fitness CSV on initialize()
    """

    def __init__(self, species: Species) -> None:
        """
        Initialize an empty population for a species.

        No I/O happens here — call initialize() to load or create
        genomes.

        :param species: The archetype to evolve; its mutation strategy
                        also defines the genome layout (it may own
                        extra genes the brain never sees)
        :type species: Species
        """
        self.species = species
        self._mutation = species.mutation()
        self.generation = 0
        self.trial = 1
        self.last_best = 0.0
        self.last_avg = 0.0
        self.history: list[tuple[float, float]] = []
        self._genomes: list[list[float]] = []
        self._trial_fitness: list[float] = []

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

    def initialize(self) -> list[list[float]]:
        """
        Load the lineage from disk or create generation 0.

        Resumes from the species' save file if a usable one exists
        (rebuilding graph history from the fitness CSV); otherwise
        starts with random genomes. If CREATURE_COUNT changed since the
        save, the loaded population is topped up with random genomes or
        trimmed to fit.

        :returns: The genomes to spawn, in scoring order
        :rtype: list[list[float]]
        """
        loaded = persistence.load_population(
            config.SAVE_DIR, self.genome_length, self.species.name
        )
        if loaded is not None:
            self.generation, genomes = loaded
            self.history = persistence.load_fitness_history(
                config.FITNESS_LOG_DIR, self.species.name, self.generation
            )
            genomes = genomes[:config.CREATURE_COUNT]
            while len(genomes) < config.CREATURE_COUNT:
                genomes.append(
                    self._mutation.random_genome(self.species.genome_length)
                )
        else:
            genomes = [
                self._mutation.random_genome(self.species.genome_length)
                for _ in range(config.CREATURE_COUNT)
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
        if config.SAVE_ENABLED:
            persistence.save_population(
                config.SAVE_DIR,
                self.species.name,
                self.generation,
                genomes,
                self.last_best,
                self.last_avg,
            )

        return genomes

    def record_trial(self, trial_fitnesses: list[float]) -> list[list[float]]:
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
        :returns: The genomes to spawn, in scoring order
        :rtype: list[list[float]]
        """
        for i, fitness in enumerate(trial_fitnesses):
            self._trial_fitness[i] += fitness

        if self.trial < config.TRIALS_PER_GENERATION:
            self.trial += 1
            return self._genomes

        return self._finish_generation()

    def _finish_generation(self) -> list[list[float]]:
        """
        Average trial fitness, record stats, breed, and save.

        :returns: The next generation's genomes
        :rtype: list[list[float]]
        """
        trials = config.TRIALS_PER_GENERATION
        fitnesses = [total / trials for total in self._trial_fitness]
        scored = list(zip(fitnesses, self._genomes))

        self.last_best = max(fitnesses)
        self.last_avg = sum(fitnesses) / len(fitnesses)
        self.history.append((self.last_best, self.last_avg))
        self._mutation.observe_generation(self.history)

        if config.FITNESS_LOG_ENABLED:
            persistence.append_fitness_entry(
                config.FITNESS_LOG_DIR,
                self.species.name,
                self.generation,
                self.last_best,
                self.last_avg,
            )

        genomes = evolution.next_generation(
            scored, config.CREATURE_COUNT, self._mutation
        )
        self.generation += 1
        self.trial = 1
        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)

        if config.SAVE_ENABLED:
            persistence.save_population(
                config.SAVE_DIR,
                self.species.name,
                self.generation,
                genomes,
                self.last_best,
                self.last_avg,
            )

        return genomes
