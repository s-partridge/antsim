"""
The AntSim world: creatures, food, and the generation lifecycle.

World is a GameElement that owns the entire simulation state. It
advances in fixed ticks, driving every living creature through the
active organism's senses -> brain -> motors pipeline, then handles
bounds, energy, and eating itself. Each generation runs a number of
trials (same genomes, fresh spawns); when the last trial ends, the
averaged scores drive breeding via the evolution module.

Rendering and input are deliberately absent — WorldView (world_view.py)
reads this object's public state and paints it, and TimeControls
(controls.py) adjusts time_scale from the keyboard.

Classes:
    Food: A food pellet position
    Creature: One simulated creature with a brain and energy budget
    World: GameElement owning creatures, food, and the GA lifecycle
"""

import math
import random

from beatclicker.engine.game_element import GameElement

from antsim import config, evolution, persistence
from antsim.brain import Brain
from antsim.organism import ORGANISMS


class Food:
    """A food pellet. Eaten pellets are respawned in place at a new position."""

    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class Creature:
    """
    One simulated creature.

    Holds position, heading, speed, energy, and the brain built from its
    genome. Sensing, thinking, and movement are orchestrated by World
    using the active organism's senses and motors.

    Instance Variables
    ==================

    :ivar genome: The flat float genome this creature's brain was built from
    :ivar brain: The neural network controlling this creature
    :ivar x, y: Position in pixels
    :ivar heading: Facing direction in radians
    :ivar speed: Current speed in px/s (persists across ticks for
                 momentum-based motors)
    :ivar energy: Current energy; the creature dies at 0
    :ivar food_eaten: Pellets consumed this generation
    :ivar time_alive: Seconds survived this generation
    :ivar alive: False once energy hits 0
    """

    def __init__(
        self, genome: list[float], brain: Brain, x: float, y: float, heading: float
    ) -> None:
        self.genome = genome
        self.brain = brain
        self.x = x
        self.y = y
        self.heading = heading
        self.speed = 0.0
        self.energy = config.ENERGY_START
        self.food_eaten = 0
        self.time_alive = 0.0
        self.alive = True

    @property
    def fitness(self) -> float:
        """
        Fitness score for selection.

        Food dominates (100 points each); survival time provides a gentle
        gradient so early random populations still have something to climb.

        :returns: The creature's fitness
        :rtype: float
        """
        return self.food_eaten * 100.0 + self.time_alive


class World(GameElement):
    """
    GameElement owning the full simulation: creatures, food, and evolution.

    On set_up, resumes from the save file or spawns generation 0 with
    random genomes. Each update runs time_scale fixed ticks advancing
    every living creature. A trial ends on timer expiry or total
    extinction; the last trial of a generation triggers breeding.

    Public state read by WorldView: organism, creatures, foods,
    generation, trial, alive_count, time_remaining, last_best,
    last_avg, history, time_scale.
    """

    def __init__(self, width: int, height: int) -> None:
        """
        Initialize the world.

        :param width: World width in pixels (matches the window)
        :type width: int
        :param height: World height in pixels (matches the window)
        :type height: int
        """
        super().__init__(name="World")
        self._width = width
        self._height = height
        self.organism = ORGANISMS[config.ORGANISM]

        self.creatures: list[Creature] = []
        self.foods: list[Food] = []
        self.generation = 0
        self.trial = 1
        self.last_best = 0.0
        self.last_avg = 0.0
        # WARNING: index-coupled parallel lists. creatures[i] is built
        # from _genomes[i] by _spawn_generation, and _trial_fitness[i]
        # accumulates that genome's score across trials. Anything that
        # reorders, filters, or resizes one of these must do the same
        # to all three together, or fitness silently credits the wrong
        # genomes.
        self._genomes: list[list[float]] = []
        self._trial_fitness: list[float] = []
        # Per-generation (best, avg) fitness pairs, oldest first —
        # rebuilt from the fitness CSV on startup, so the graph curve
        # survives restarts without growing the save file.
        self.history: list[tuple[float, float]] = []
        self.time_scale = config.TIME_SCALE_DEFAULT
        self._gen_time = 0.0

    @property
    def width(self) -> int:
        """World width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """World height in pixels."""
        return self._height

    @property
    def alive_count(self) -> int:
        """Number of creatures still alive this generation."""
        return sum(1 for c in self.creatures if c.alive)

    @property
    def time_remaining(self) -> float:
        """Seconds left before this generation is scored and rebred."""
        return max(0.0, config.GENERATION_SECONDS - self._gen_time)

    def _on_set_up(self) -> None:
        """
        Spawn the initial population and scatter food.

        Resumes from the save file if a usable one exists; otherwise
        starts generation 0 with random genomes. If CREATURE_COUNT
        changed since the save, the loaded population is topped up with
        random genomes or trimmed to fit.
        """
        length = self.organism.genome_length

        loaded = persistence.load_population(
            config.SAVE_PATH, length, self.organism.name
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
        self._spawn_generation(genomes)
        self.foods = [self._random_food() for _ in range(config.FOOD_COUNT)]

    def _on_update(self, dt: float) -> None:
        """
        Advance the simulation by time_scale fixed ticks.

        Wall-clock dt is deliberately ignored: the sim always steps in
        FIXED_DT increments so behavior is identical at any frame rate
        or fast-forward speed.

        :param dt: Time elapsed since last frame in seconds (unused)
        :type dt: float
        """
        for _ in range(self.time_scale):
            self._tick(config.FIXED_DT)

    def _tick(self, dt: float) -> None:
        """
        Advance the simulation one fixed tick.

        Updates every living creature, then checks whether the generation
        should end (timer expired or all creatures dead).

        :param dt: Simulated time for this tick in seconds (FIXED_DT)
        :type dt: float
        """
        self._gen_time += dt

        for creature in self.creatures:
            if creature.alive:
                self._update_creature(creature, dt)

        if self.alive_count == 0 or self._gen_time >= config.GENERATION_SECONDS:
            self._end_trial()

    def _update_creature(self, creature: Creature, dt: float) -> None:
        """
        Drive one creature for one tick: sense, think, move, drain, eat.

        Sensing and movement are delegated to the active organism's
        senses and motors; the world handles bounds, energy, and eating.

        :param creature: The creature to update
        :type creature: Creature
        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        creature.time_alive += dt

        inputs = self.organism.senses.sense(self, creature)
        outputs = creature.brain.forward(inputs)
        effort = self.organism.motors.apply(creature, outputs, dt)

        # Walls are solid: clamp position, no wrap-around.
        r = config.CREATURE_RADIUS
        creature.x = min(max(creature.x, r), self._width - r)
        creature.y = min(max(creature.y, r), self._height - r)

        # Moving costs extra energy — idling is cheap but earns nothing.
        drain = config.ENERGY_DRAIN + config.ENERGY_MOVE_DRAIN * effort
        creature.energy -= drain * dt

        # Eat if close enough after moving. The pellet respawns elsewhere,
        # keeping total food constant.
        target = self.nearest_food(creature)
        if target is not None and math.hypot(
            target.x - creature.x, target.y - creature.y
        ) <= config.EAT_DISTANCE:
            creature.food_eaten += 1
            creature.energy = min(
                creature.energy + config.FOOD_ENERGY, config.ENERGY_MAX
            )
            replacement = self._random_food()
            target.x = replacement.x
            target.y = replacement.y

        if creature.energy <= 0:
            creature.alive = False

    def _end_trial(self) -> None:
        """
        Bank this trial's fitness and either start the next trial or
        finish the generation.

        Between trials the same genomes respawn at fresh random
        positions with fresh food — averaging across trials is what
        removes spawn luck from selection.
        """
        # Relies on the index coupling documented in __init__:
        # creatures[i] embodies _genomes[i].
        for i, creature in enumerate(self.creatures):
            self._trial_fitness[i] += creature.fitness

        if self.trial < config.TRIALS_PER_GENERATION:
            self.trial += 1
            self._gen_time = 0.0
            self._spawn_generation(self._genomes)
            self.foods = [self._random_food() for _ in range(config.FOOD_COUNT)]
        else:
            self._finish_generation()

    def _finish_generation(self) -> None:
        """Average trial fitness, breed the next population, and respawn."""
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
        self._gen_time = 0.0
        self._genomes = genomes
        self._trial_fitness = [0.0] * len(genomes)
        self._spawn_generation(genomes)
        self.foods = [self._random_food() for _ in range(config.FOOD_COUNT)]

        if config.SAVE_ENABLED:
            persistence.save_population(
                config.SAVE_PATH,
                self.organism.name,
                self.generation,
                genomes,
                self.last_best,
                self.last_avg,
            )

    def _spawn_generation(self, genomes: list[list[float]]) -> None:
        """
        Create creatures from genomes at random positions and headings.

        :param genomes: One genome per creature to spawn
        :type genomes: list[list[float]]
        """
        r = config.CREATURE_RADIUS
        self.creatures = [
            Creature(
                genome,
                brain=self.organism.build_brain(genome),
                x=random.uniform(r, self._width - r),
                y=random.uniform(r, self._height - r),
                heading=random.uniform(0, 2 * math.pi),
            )
            for genome in genomes
        ]

    def _random_food(self) -> Food:
        """Create a food pellet at a random in-bounds position."""
        margin = config.FOOD_RADIUS
        return Food(
            x=random.uniform(margin, self._width - margin),
            y=random.uniform(margin, self._height - margin),
        )

    def nearest_food(self, creature: Creature) -> Food | None:
        """
        Find the food pellet closest to a creature.

        Public so sensor suites can use it.

        :param creature: The creature doing the sensing
        :type creature: Creature
        :returns: The nearest food pellet, or None if the world has no food
        :rtype: Food or None
        """
        if not self.foods:
            return None
        return min(
            self.foods,
            key=lambda f: (f.x - creature.x) ** 2 + (f.y - creature.y) ** 2,
        )
