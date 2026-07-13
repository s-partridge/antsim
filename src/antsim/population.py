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
                for one organism's lineage
"""

from antsim import config, evolution, persistence
from antsim.organism import Organism


class Population:
    """
    The evolving lineage of one organism.

    Each generation runs TRIALS_PER_GENERATION trials; a genome's
    fitness is its average across them. When the last trial is banked,
    the population breeds, advances the generation counter, logs and
    saves, and hands the new genomes back for spawning.

    Ordering contract: the fitness list passed to record_trial() must
    be index-aligned with the genomes returned by initialize() /
    record_trial() — fitness[i] scores genomes[i]. The World preserves
    this by spawning creatures in genome order (see the matching
    warning in world.py).

    Instance Variables
    ==================

    :ivar organism: The archetype this lineage belongs to
    :ivar generation: Completed-generation counter
    :ivar trial: Current trial number, 1-based
    :ivar last_best: Best averaged fitness of the last finished generation
    :ivar last_avg: Mean averaged fitness of the last finished generation
    :ivar history: Per-generation (best, avg) pairs, oldest first,
                   rebuilt from the fitness CSV on initialize()
    """

    def __init__(self, organism: Organism) -> None:
        """
        Initialize an empty population for an organism.

        No I/O happens here — call initialize() to load or create
        genomes.

        :param organism: The archetype to evolve
        :type organism: Organism
        """
        self.organism = organism
        self.generation = 0
        self.trial = 1
        self.last_best = 0.0
        self.last_avg = 0.0
        self.history: list[tuple[float, float]] = []
        self._genomes: list[list[float]] = []
        self._trial_fitness: list[float] = []

    def initialize(self) -> list[list[float]]:
        """
        Load the lineage from disk or create generation 0.

        Resumes from the organism's save file if a usable one exists
        (rebuilding graph history from the fitness CSV); otherwise
        starts with random genomes. If CREATURE_COUNT changed since the
        save, the loaded population is topped up with random genomes or
        trimmed to fit.

        :returns: The genomes to spawn, in scoring order
        :rtype: list[list[float]]
        """
        length = self.organism.genome_length

        loaded = persistence.load_population(
            config.SAVE_DIR, length, self.organism.name
        )
        if loaded is not None:
            self.generation, genomes = loaded
            self.history = persistence.load_fitness_history(
                config.FITNESS_LOG_DIR, self.organism.name, self.generation
            )
            genomes = genomes[:config.CREATURE_COUNT]
            while len(genomes) < config.CREATURE_COUNT:
                genomes.append(evolution.random_genome(length))
        else:
            genomes = [
                evolution.random_genome(length)
                for _ in range(config.CREATURE_COUNT)
            ]

        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)

        # Write the slot immediately rather than waiting for the first
        # generation end: a lineage resumed from the legacy shared file
        # migrates to its per-organism slot at startup, and a fresh
        # lineage is resumable before its first generation completes.
        if config.SAVE_ENABLED:
            persistence.save_population(
                config.SAVE_DIR,
                self.organism.name,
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

        if config.FITNESS_LOG_ENABLED:
            persistence.append_fitness_entry(
                config.FITNESS_LOG_DIR,
                self.organism.name,
                self.generation,
                self.last_best,
                self.last_avg,
            )

        genomes = evolution.next_generation(scored, config.CREATURE_COUNT)
        self.generation += 1
        self.trial = 1
        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)

        if config.SAVE_ENABLED:
            persistence.save_population(
                config.SAVE_DIR,
                self.organism.name,
                self.generation,
                genomes,
                self.last_best,
                self.last_avg,
            )

        return genomes
