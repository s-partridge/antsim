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

import numpy as np

from beatclicker.engine.game_element import GameElement

from antsim import config
from antsim.brain import BrainBatch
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
        self._brains: BrainBatch | None = None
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
        clock frame rate never affects behavior.

        The tick is a simultaneous step, run in phases: every creature
        perceives the same world state, then every creature acts on
        what it perceived, then eating is resolved. No creature sees
        the consequences of another's action within the same tick, so
        position in the creature list confers no advantage.

        Perception and thought run for the whole roster, dead included,
        which keeps every batch index-aligned with the genome order the
        brains were stacked in. It costs nothing in a vectorized
        implementation — the same array op either way — and the dead
        are simply not acted on.

        :param dt: Simulated time for this tick in seconds (FIXED_DT)
        :type dt: float
        """
        self._gen_time += dt

        # Perceive: every creature reads the same world state.
        inputs = self.species.senses.sense_all(self, self.creatures)

        # Decide: brains are pure, so order is irrelevant here.
        outputs = self._brains.forward_all(inputs)

        # Act: movement and its energy cost, for the living only.
        living = []
        for creature, output in zip(self.creatures, outputs):
            if creature.alive:
                self._act(creature, output, dt)
                living.append(creature)

        # Everyone has moved; book this tick's neighbor geometry.
        self._accumulate_neighbor_stats(living, dt)

        # Eat only after everyone has moved.
        self._resolve_eating(living)

        for creature in living:
            if creature.energy <= 0:
                creature.alive = False

        if self.alive_count == 0 or self._gen_time >= self._generation_seconds:
            self._end_trial()

    def _act(self, creature: Creature, outputs: list[float], dt: float) -> None:
        """
        Apply one creature's decision: move, stay in bounds, pay for it.

        Movement is delegated to the active species' motors; the world
        handles bounds and energy.

        :param creature: The creature to move
        :type creature: Creature
        :param outputs: Its brain's output activations
        :type outputs: list[float]
        :param dt: Simulated time for this tick in seconds
        :type dt: float
        """
        creature.time_alive += dt
        effort = self.species.motors.apply(creature, outputs, dt)

        # Walls are solid: clamp position, no wrap-around.
        r = config.CREATURE_RADIUS
        creature.x = min(max(creature.x, r), self._width - r)
        creature.y = min(max(creature.y, r), self._height - r)

        # Moving costs extra energy — idling is cheap but earns nothing.
        drain = config.ENERGY_DRAIN + config.ENERGY_MOVE_DRAIN * (effort * effort)
        creature.energy -= drain * dt
        creature.energy_spent += drain * dt

        # Sampled post-drain, pre-eat; a dead creature is never acted
        # on, so dead time adds nothing to the integral.
        creature.energy_integral += max(creature.energy, 0.0) * dt

    def _accumulate_neighbor_stats(
        self, living: list[Creature], dt: float
    ) -> None:
        """
        Book one tick of company and dispersal for every living creature.

        Both integrals come from one smooth long-tail kernel: a peer at
        distance d weighs R / (R + d), where R is NEIGHBOR_RADIUS —
        1.0 at contact, 0.5 at distance R, fading toward zero without
        ever cutting off. The long tail is the point: a hard boundary
        (or a kernel with finite support) leaves no reward for
        approaching a distant group, so selection can't discover
        gap-crossing; here every pixel of approach pays at every range.
        The kernel is also bounded at contact, unlike 1/d, so the score
        can't be dominated by a single stacked peer.

        Company is the *sum* of peer weights — crowd size matters, a
        creature amid many close peers books more than one in a pair.
        Dispersal is the *mean* of the complements d / (R + d), so it
        stays in [0, 1] and is not inflated by mere headcount; the
        nearest peers dominate the penalty, which is what pushes true
        spreading rather than corner-camping.

        Only the living participate on either side: the dead accumulate
        nothing and weigh nothing. A creature with no living peers
        books zero company and full dispersal.

        :param living: The creatures still alive this tick
        :type living: list[Creature]
        :param dt: Simulated time for this tick in seconds
        :type dt: float
        """
        radius = config.NEIGHBOR_RADIUS
        if len(living) < 2:
            for creature in living:
                creature.dispersal_integral += dt
            return

        x = np.fromiter((c.x for c in living), float, len(living))
        y = np.fromiter((c.y for c in living), float, len(living))
        dx = x[None, :] - x[:, None]
        dy = y[None, :] - y[:, None]
        distance = np.hypot(dx, dy)
        # An infinite self-distance makes the kernel weigh self as
        # exactly zero, excluding it from both integrals.
        np.fill_diagonal(distance, np.inf)

        closeness = radius / (radius + distance)
        company = closeness.sum(axis=1)
        # Complement identity: mean of d/(R+d) over the n-1 peers.
        dispersal = 1.0 - company / (len(living) - 1)

        for creature, near_total, spread in zip(living, company, dispersal):
            creature.company_integral += float(near_total) * dt
            creature.dispersal_integral += float(spread) * dt

    def _resolve_eating(self, living: list[Creature]) -> None:
        """
        Let every creature try to eat, and share out what they reach.

        Each creature claims the nearest pellet within EAT_DISTANCE, so
        nobody eats more than one pellet per tick. Food is rival but
        divisible: a pellet is worth FOOD_ENERGY no matter how many
        reach it, so n claimants take FOOD_ENERGY / n each. Crowding
        therefore costs exactly what it should, and no tie-break is
        needed — within a tick there is no "first", so every claimant
        is equally entitled and list position confers nothing.

        Fitness credit splits with the energy: a shared meal that paid
        full credit would leave crowding free where it actually counts.

        Eaten pellets respawn elsewhere, keeping total food constant.

        :param living: The creatures still alive this tick
        :type living: list[Creature]
        """
        if not living or not self.foods:
            return

        # One (C, F) pass for the whole roster rather than a scan per
        # creature; argmin resolves ties to the lowest index, matching
        # the strict "<" in _nearest_food_index.
        x = np.fromiter((c.x for c in living), float, len(living))
        y = np.fromiter((c.y for c in living), float, len(living))
        food_x = np.fromiter((f.x for f in self.foods), float, len(self.foods))
        food_y = np.fromiter((f.y for f in self.foods), float, len(self.foods))

        dx = food_x[None, :] - x[:, None]
        dy = food_y[None, :] - y[:, None]
        distance_squared = dx * dx + dy * dy

        nearest = np.argmin(distance_squared, axis=1)
        to_nearest = distance_squared[np.arange(len(living)), nearest]
        in_reach = to_nearest <= config.EAT_DISTANCE ** 2

        claims: dict[int, list[Creature]] = {}
        for creature, index, reached in zip(living, nearest, in_reach):
            if reached:
                claims.setdefault(int(index), []).append(creature)

        for index, claimants in claims.items():
            share = 1.0 / len(claimants)
            for creature in claimants:
                creature.food_eaten += share
                # Only what fits under the cap is banked; the rest of
                # the meal is wasted, and the accounting says so.
                absorbed = min(
                    config.FOOD_ENERGY * share,
                    config.ENERGY_MAX - creature.energy,
                )
                creature.energy += absorbed
                creature.energy_absorbed += absorbed
            replacement = self._random_food()
            self.foods[index].x = replacement.x
            self.foods[index].y = replacement.y

    def _nearest_food_index(
        self, creature: Creature
    ) -> tuple[int | None, float]:
        """
        Index of the pellet nearest a creature, and its squared distance.

        :param creature: The creature to search from
        :type creature: Creature
        :returns: (index, squared distance), or (None, inf) if no food
        :rtype: tuple[int or None, float]
        """
        best_index = None
        best_distance = math.inf

        for index, food in enumerate(self.foods):
            distance = (food.x - creature.x) ** 2 + (food.y - creature.y) ** 2
            if distance < best_distance:
                best_distance = distance
                best_index = index

        return best_index, best_distance

    def _end_trial(self) -> None:
        """
        Report the trial's fitness to the population and respawn.

        The population hands back the genomes for what comes next —
        the same ones for another trial, or a freshly bred generation.
        The world doesn't need to know which.
        """
        # Scoring is the species' fitness policy's business; the world
        # only supplies the finished counters and the trial length.
        policy = self.species.fitness
        # Pellets per creature per second: a policy-independent
        # yardstick logged alongside fitness, comparable across
        # policies and trial lengths. Never used for selection.
        pellet_rate = sum(
            creature.food_eaten for creature in self.creatures
        ) / (len(self.creatures) * self._generation_seconds)
        genomes = self.population.record_trial(
            [
                policy.score(creature, self._generation_seconds)
                for creature in self.creatures
            ],
            pellet_rate=pellet_rate,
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
                x=random.uniform(r, self._width - r),
                y=random.uniform(r, self._height - r),
                heading=random.uniform(0, 2 * math.pi),
            )
            for genome in genomes
        ]
        # One batch for the whole roster, stacked in genome order —
        # index i is creatures[i] for every phase of every tick. Fresh
        # each spawn, which is also what resets recurrent memory.
        self._brains = self.population.build_brains(genomes)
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
        index, _distance = self._nearest_food_index(creature)
        return None if index is None else self.foods[index]
