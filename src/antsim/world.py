"""
The AntSim world: space, physics, and tick orchestration.

World is a GameElement owning the spatial simulation. The engine's
fixed-update phase steps it in fixed increments (Chrono schedules the
per-frame step count), and each tick drives every living creature
through the active species' senses -> brain -> motors pipeline, then
handles bounds, energy, and eating itself. Trial and generation
bookkeeping — scoring, breeding, persistence — belongs to the injected
Population; the World only reports fitness to it and spawns whatever
genomes it hands back.

Rendering and input are deliberately absent — WorldView (world_view.py)
reads this object's public state and paints it, and TimeControls
(controls.py) adjusts fast-forward on the engine's Chrono.

Classes:
    World: GameElement owning creatures, food, and the tick loop
"""

import math
import random

from beatclicker.engine.game_element import GameElement

from antsim import config
from antsim.creature import Creature
from antsim.food import Food
from antsim.food_spawner import FoodSpawner, RandomFoodSpawner, ClusteredFoodSpawner
from antsim.population import Population

FOOD_NUCLEUS_COUNT = 8
FOOD_GAUSSIAN_SIGMA = 32
class World(GameElement):
    """
    GameElement owning the spatial simulation.

    On set_up, spawns the population's genomes (loaded or fresh). The
    engine's fixed-update phase advances every living creature one
    fixed tick at a time. A trial ends on timer expiry or total
    extinction; the Population decides whether that starts another
    trial or a new generation.

    Creatures and food are GameElement children of the World, so every
    world inhabitant lives in the element tree and gets lifecycle
    management. They are deliberately passive there (updatable=False):
    the World steps creatures itself, in genome order, from its own
    _on_fixed_update. The typed lists below remain the authoritative
    views; the child list mirrors them and holds nothing else.

    Public state read by WorldView: species, population, creatures,
    foods, alive_count, time_remaining.

    Instance Variables
    ==================

    :ivar species: The active archetype (from the population)
    :ivar population: The evolving lineage this world embodies
    :ivar creatures: Live creature entities, in genome-scoring order
    :ivar foods: Food pellets currently in the world
    """

    def __init__(
        self,
        width: int,
        height: int,
        population: Population,
        *,
        food_count: int,
        generation_seconds: float,
    ) -> None:
        """
        Initialize the world.

        :param width: World width in pixels (matches the window)
        :type width: int
        :param height: World height in pixels (matches the window)
        :type height: int
        :param population: The lineage to embody and evolve
        :type population: Population
        :param food_count: Pellets kept in the world at all times
        :type food_count: int
        :param generation_seconds: Trial length before timer expiry
        :type generation_seconds: float
        """
        super().__init__(name="World")
        self._width = width
        self._height = height
        self._food_count = food_count
        self._generation_seconds = generation_seconds
        self.population = population
        self.species = population.species
        self.food_spawner = ClusteredFoodSpawner(0, 0, width, height, config.FOOD_RADIUS, FOOD_NUCLEUS_COUNT, FOOD_GAUSSIAN_SIGMA)

        # WARNING: ordering contract with Population — creatures[i]
        # embodies the i-th genome the population handed out, and the
        # fitness list reported back in _end_trial() must keep that
        # order. _spawn_generation preserves it; anything that reorders
        # or filters creatures must not change what gets reported.
        self.creatures: list[Creature] = []
        self.foods: list[Food] = []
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
        """Number of creatures still alive this trial."""
        return sum(1 for c in self.creatures if c.alive)

    @property
    def time_remaining(self) -> float:
        """Seconds left before this trial ends."""
        return max(0.0, self._generation_seconds - self._gen_time)

    def _on_set_up(self) -> None:
        """
        Spawn the population's initial genomes and scatter food.

        Entities added here are set up by the sealed set_up() cascade,
        which runs children after this hook returns.
        """
        self._populate(self.population.initialize())

    def _on_fixed_update(self, dt: float) -> None:
        """
        Advance the simulation one fixed tick.

        Driven by the engine's fixed-update phase — Chrono schedules
        how many ticks run per frame (fast-forward included), so wall-
        clock frame rate never affects behavior. Updates every living
        creature, then checks whether the trial should end (timer
        expired or all creatures dead).

        :param dt: Simulated time for this tick in seconds (FIXED_DT)
        :type dt: float
        """
        self._gen_time += dt

        for creature in self.creatures:
            if creature.alive:
                self._update_creature(creature, dt)

        if self.alive_count == 0 or self._gen_time >= self._generation_seconds:
            self._end_trial()

    def _update_creature(self, creature: Creature, dt: float) -> None:
        """
        Drive one creature for one tick: sense, think, move, drain, eat.

        Sensing and movement are delegated to the active species'
        senses and motors; the world handles bounds, energy, and eating.

        :param creature: The creature to update
        :type creature: Creature
        :param dt: Time elapsed since last frame in seconds
        :type dt: float
        """
        creature.time_alive += dt

        inputs = self.species.senses.sense(self, creature)
        outputs = creature.brain.forward(inputs)
        effort = self.species.motors.apply(creature, outputs, dt)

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
        Report the trial's fitness to the population and respawn.

        The population hands back the genomes for what comes next —
        the same ones for another trial, or a freshly bred generation.
        The world doesn't need to know which.
        """
        genomes = self.population.record_trial(
            [creature.fitness for creature in self.creatures]
        )
        self._gen_time = 0.0
        self._despawn_entities()
        self.food_spawner.regenerate()
        self._populate(genomes)
        # Mid-run replacements set up here; the initial spawn instead
        # relies on the sealed set_up() cascade (see _on_set_up).
        for child in self._children:
            child.set_up()

    def _populate(self, genomes: list[list[float]]) -> None:
        """
        Create a fresh set of creatures and food as children.

        Creature order must match genome order — see the ordering
        contract noted in __init__. add_child does not set children
        up; each call site decides when that happens.

        :param genomes: One genome per creature to spawn
        :type genomes: list[list[float]]
        """
        r = config.CREATURE_RADIUS
        self.creatures = [
            Creature(
                genome,
                brain=self.population.build_brain(genome),
                x=random.uniform(r, self._width - r),
                y=random.uniform(r, self._height - r),
                heading=random.uniform(0, 2 * math.pi),
            )
            for genome in genomes
        ]
        self.foods = [self._random_food() for _ in range(self._food_count)]

        for creature in self.creatures:
            self.add_child(creature)
        for food in self.foods:
            self.add_child(food)

    def _despawn_entities(self) -> None:
        """
        Tear down and disown every entity in the world.

        The engine has no remove_child, so the child list is cleared
        directly — safe because World's children are exactly its
        entities, all of which are being replaced.
        """
        for child in reversed(self._children):
            child.tear_down()
        self._children.clear()
        self.creatures = []
        self.foods = []

    def _random_food(self) -> Food:
        """Create a food pellet at a random in-bounds position."""
        margin = config.FOOD_RADIUS
        return self.food_spawner.spawn_food()
#        return Food(
#            x=random.uniform(margin, self._width - margin),
#            y=random.uniform(margin, self._height - margin),
#        )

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

        def squared_distance_to(food: Food) -> float:
            """Squared distance from the creature to a pellet."""
            return (food.x - creature.x) ** 2 + (food.y - creature.y) ** 2

        return min(self.foods, key=squared_distance_to)
