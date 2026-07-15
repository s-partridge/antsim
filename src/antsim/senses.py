"""
Sensor suites: how a creature perceives the world.

A Senses implementation turns world + creature state into the flat
input vector fed to the brain. Different species can carry different
sensor suites; the brain's input layer is sized from input_count, so
swapping senses changes genome length.

Two sensor families live here. The Senses family produces a fixed
flat vector for flat brains (MLP/RNN). The EntitySenses family
produces a variable-size *set* of per-entity tuples plus a fixed
extras vector, for set-pooling brains (SetBrain) — the entity count
never appears in any architecture, so anything from zero to the whole
world can be perceived at once.

Classes:
    Senses: ABC for flat-vector sensor suites
    FoodCompass: Bearing/distance to nearest food, plus energy and bias
    SpeedAwareCompass: FoodCompass plus proprioceptive speed input
    WhiskerSenses: Sector-based food proximity across a forward arc
    EntitySenses: ABC for set-of-entities sensor suites
    EntityVision: Egocentric entity tuples within range (and optional
                  field of view), tagged by kind

Functions:
    kind_tag: Deterministic identity scalar for an entity kind name
    wall_proximity_ahead: Proximity of the wall along the heading ray
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from antsim import config

if TYPE_CHECKING:
    from antsim.creature import Creature
    from antsim.world import World

def kind_tag(name: str) -> float:
    """
    Deterministic identity scalar in [0, 1) for an entity kind name.

    Stable across runs and machines (unlike built-in hash()), so brains
    can evolve against it. The value carries no designed meaning — two
    unrelated kinds may land close together and "smell alike" until an
    encoder learns to split them; that ambiguity is a mechanic, not an
    error.

    :param name: The kind name, e.g. "food" or a species name
    :type name: str
    :returns: The kind's identity scalar
    :rtype: float
    """
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# Kind tags for the two entity streams. CREATURE_KIND deliberately
# reads the active species at import: when multiple species share a
# world this single tag must become per-species, and sourcing it here
# guarantees that omission breaks loudly rather than silently.
FOOD_KIND = kind_tag("food")
CREATURE_KIND = kind_tag(config.SPECIES)


def wall_proximity_ahead(
    world: "World", creature: "Creature", vision_range: float
) -> float:
    """
    Proximity of the wall straight ahead: 0.0 beyond vision range,
    rising to 1.0 at the wall.

    :param world: The world providing the bounds
    :type world: World
    :param creature: The creature doing the sensing
    :type creature: Creature
    :param vision_range: Distance at which the signal fades to zero
    :type vision_range: float
    :returns: Wall proximity in 0..1
    :rtype: float
    """
    dir_x = math.cos(creature.heading)
    dir_y = math.sin(creature.heading)

    distance = math.inf
    if dir_x > 1e-9:
        distance = min(distance, (world.width - creature.x) / dir_x)
    elif dir_x < -1e-9:
        distance = min(distance, -creature.x / dir_x)
    if dir_y > 1e-9:
        distance = min(distance, (world.height - creature.y) / dir_y)
    elif dir_y < -1e-9:
        distance = min(distance, -creature.y / dir_y)

    if distance > vision_range:
        return 0.0
    return 1.0 - distance / vision_range


def wall_proximity_ahead_all(
    world: "World",
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    vision_range: float,
) -> np.ndarray:
    """
    wall_proximity_ahead for a whole population at once.

    :param world: The world providing the bounds
    :type world: World
    :param x: Creature x positions, one per creature
    :type x: np.ndarray
    :param y: Creature y positions, one per creature
    :type y: np.ndarray
    :param heading: Creature headings in radians
    :type heading: np.ndarray
    :param vision_range: Distance at which the signal fades to zero
    :type vision_range: float
    :returns: Wall proximity in 0..1, one per creature
    :rtype: np.ndarray
    """
    dir_x = np.cos(heading)
    dir_y = np.sin(heading)

    # Distance along the heading ray to each axis' wall. A ray running
    # (near enough) parallel to an axis never meets those walls, hence
    # the 1e-9 dead zone and the infinities — np.minimum then picks
    # whichever wall is actually hit first.
    to_x_wall = np.full(x.shape, np.inf)
    rightward = dir_x > 1e-9
    leftward = dir_x < -1e-9
    to_x_wall[rightward] = (world.width - x[rightward]) / dir_x[rightward]
    to_x_wall[leftward] = -x[leftward] / dir_x[leftward]

    to_y_wall = np.full(y.shape, np.inf)
    downward = dir_y > 1e-9
    upward = dir_y < -1e-9
    to_y_wall[downward] = (world.height - y[downward]) / dir_y[downward]
    to_y_wall[upward] = -y[upward] / dir_y[upward]

    distance = np.minimum(to_x_wall, to_y_wall)
    return np.where(
        distance > vision_range, 0.0, 1.0 - distance / vision_range
    )


class Senses(ABC):
    """
    Abstract base class for sensor suites.

    Implementations declare how many inputs they produce and compute
    the input vector each tick. The vector length must always equal
    input_count — the brain's input layer is sized from it.

    One instance is shared by every creature of a species, so
    implementations must be stateless: parameters set in __init__ only,
    no per-creature or per-tick state. Anything a creature must
    remember belongs on the Creature or in a (stateful) Brain.
    """

    @property
    @abstractmethod
    def input_count(self) -> int:
        """Number of floats sense() produces."""

    def sense_all(self, world: "World", creatures: list["Creature"]):
        """
        Perceive on behalf of a whole population, in spawn order.

        The World senses through this, never through sense() — a suite
        that can compute every creature's view in a few array
        operations overrides it. The default just loops, which is
        correct for any suite and is the reference the vectorized ones
        are measured against.

        The return value is passed straight to the species' BrainBatch
        and is opaque to everything in between, so a vectorized suite
        may hand over arrays rather than the per-creature vectors
        sense() produces. Senses and brain are already required to
        agree on input shape (BrainSpec is handed the suite for exactly
        that reason); this is the same pairing, one layer down.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: A payload for the species' BrainBatch
        """
        return [self.sense(world, creature) for creature in creatures]

    @abstractmethod
    def sense(self, world: "World", creature: "Creature") -> list[float]:
        """
        Compute the brain's input vector for one creature.

        :param world: The world being sensed
        :type world: World
        :param creature: The creature doing the sensing
        :type creature: Creature
        :returns: Input vector of length input_count
        :rtype: list[float]
        """


class FoodCompass(Senses):
    """
    The original sensor suite: a compass needle to the nearest food.

    Inputs (5): sin and cos of the bearing to the nearest food relative
    to heading, normalized distance, own energy fraction, and a
    constant bias of 1.0.

    Note the compass is omniscient in direction: bearing points at the
    nearest food at any distance, only the distance channel saturates
    at vision_range. A world with no food at all reads as a zero
    bearing vector (a needle pointing nowhere) with the distance
    channel saturated — the same signal shape as "nothing nearby".
    """

    def __init__(self, vision_range: float) -> None:
        """
        Initialize the compass.

        :param vision_range: Distance at which the food-distance input
                             saturates to 1.0
        :type vision_range: float
        """
        self._vision_range = vision_range

    @property
    def input_count(self) -> int:
        return 5

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        target = world.nearest_food(creature)
        if target is None:
            return [
                0.0,
                0.0,
                1.0,
                creature.energy / config.ENERGY_MAX,
                1.0,
            ]

        dx = target.x - creature.x
        dy = target.y - creature.y
        distance = math.hypot(dx, dy)
        rel_angle = math.atan2(dy, dx) - creature.heading
        return [
            math.sin(rel_angle),
            math.cos(rel_angle),
            min(distance / self._vision_range, 1.0),
            creature.energy / config.ENERGY_MAX,
            1.0,
        ]

    def sense_all(self, world: "World", creatures: list["Creature"]) -> np.ndarray:
        """
        Perceive for the whole population as one (C, 5) array.

        Finds each creature's nearest pellet with a single argmin over
        the (C, F) distance matrix rather than one scan per creature.
        argmin resolves ties to the lowest index, matching the strict
        "<" in World._nearest_food_index.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: One input vector per creature
        :rtype: np.ndarray
        """
        count = len(creatures)
        energy = np.fromiter((c.energy for c in creatures), float, count)
        energy_fraction = energy / config.ENERGY_MAX

        if not world.foods:
            # No food anywhere: a needle pointing nowhere, distance
            # saturated — the same shape as "nothing nearby".
            return np.stack(
                (
                    np.zeros(count),
                    np.zeros(count),
                    np.ones(count),
                    energy_fraction,
                    np.ones(count),
                ),
                axis=-1,
            )

        x = np.fromiter((c.x for c in creatures), float, count)
        y = np.fromiter((c.y for c in creatures), float, count)
        heading = np.fromiter((c.heading for c in creatures), float, count)

        food_x = np.fromiter((f.x for f in world.foods), float, len(world.foods))
        food_y = np.fromiter((f.y for f in world.foods), float, len(world.foods))

        dx = food_x[None, :] - x[:, None]
        dy = food_y[None, :] - y[:, None]
        nearest = np.argmin(dx * dx + dy * dy, axis=1)

        rows = np.arange(count)
        near_dx = dx[rows, nearest]
        near_dy = dy[rows, nearest]
        distance = np.hypot(near_dx, near_dy)
        rel_angle = np.arctan2(near_dy, near_dx) - heading

        return np.stack(
            (
                np.sin(rel_angle),
                np.cos(rel_angle),
                np.minimum(distance / self._vision_range, 1.0),
                energy_fraction,
                np.ones(count),
            ),
            axis=-1,
        )


class SpeedAwareCompass(FoodCompass):
    """
    FoodCompass plus proprioception: the creature feels its own speed.

    Meant to pair with momentum-based motors, where the brain can't
    infer velocity from its own thrust command and needs feedback to
    brake and corner deliberately.

    Inputs (6): the five FoodCompass inputs, then speed normalized by
    the species' top speed.
    """

    def __init__(self, vision_range: float, max_speed: float) -> None:
        """
        Initialize the compass.

        :param vision_range: Distance at which the food-distance input
                             saturates to 1.0
        :type vision_range: float
        :param max_speed: Normalization constant for the speed input;
                          should match the paired motors' top speed
        :type max_speed: float
        """
        super().__init__(vision_range)
        self._max_speed = max_speed

    @property
    def input_count(self) -> int:
        return 6

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        inputs = super().sense(world, creature)
        inputs.append(min(creature.speed / self._max_speed, 1.0))
        return inputs

    def sense_all(self, world: "World", creatures: list["Creature"]) -> np.ndarray:
        """
        The compass's (C, 5) array with a speed column appended.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: One input vector per creature
        :rtype: np.ndarray
        """
        compass = super().sense_all(world, creatures)
        speed = np.fromiter((c.speed for c in creatures), float, len(creatures))
        normalized = np.minimum(speed / self._max_speed, 1.0)
        return np.concatenate((compass, normalized[:, None]), axis=1)


class WhiskerSenses(Senses):
    """
    Sector-based food sensing across a forward arc.

    The field of view is split into sector_count equal wedges. Each
    wedge reports the proximity of the strongest food signal inside it:
    1.0 for food at zero distance, fading linearly to 0.0 at
    vision_range. Food outside the arc or beyond vision range is
    invisible — unlike FoodCompass there is no world-spanning needle,
    so searching is a real behavior.

    Unlike a compass this input schema is world-agnostic: wedges could
    carry additional channels (obstacles, other creatures) without
    changing the scheme.

    Inputs (sector_count + 3): one proximity per wedge (leftmost
    first), wall proximity straight ahead, energy fraction, and a
    constant bias of 1.0.

    A world with no food needs no special case here: every wedge simply
    reads 0.0 — silence is the natural zero of this encoding.
    """

    def __init__(
        self, sector_count: int, fov_degrees: float, vision_range: float
    ) -> None:
        """
        Initialize the whiskers.

        :param sector_count: Number of wedges across the field of view
        :type sector_count: int
        :param fov_degrees: Total field of view centered on heading
        :type fov_degrees: float
        :param vision_range: Distance at which signals fade to zero
        :type vision_range: float
        """
        self._sector_count = sector_count
        self._fov = math.radians(fov_degrees)
        self._vision_range = vision_range

    @property
    def input_count(self) -> int:
        return self._sector_count + 3

    def sense(self, world: "World", creature: "Creature") -> list[float]:
        half_fov = self._fov / 2
        sectors = [0.0] * self._sector_count

        for food in world.foods:
            dx = food.x - creature.x
            dy = food.y - creature.y
            distance = math.hypot(dx, dy)
            if distance > self._vision_range:
                continue

            rel_angle = math.atan2(dy, dx) - creature.heading
            rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(rel_angle) > half_fov:
                continue

            index = min(
                int((rel_angle + half_fov) / self._fov * self._sector_count),
                self._sector_count - 1,
            )
            intensity = 1.0 - distance / self._vision_range
            sectors[index] = max(sectors[index], intensity)

        return sectors + [
            wall_proximity_ahead(world, creature, self._vision_range),
            creature.energy / config.ENERGY_MAX,
            1.0,
        ]

    def sense_all(self, world: "World", creatures: list["Creature"]) -> np.ndarray:
        """
        Perceive for the whole population as one (C, sectors + 3) array.

        Each wedge is resolved with one masked max over the (C, F)
        geometry. Looping the wedges rather than scattering into them
        keeps this to a handful of array operations — sector_count is
        small and fixed, while the entity count is neither.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: One input vector per creature
        :rtype: np.ndarray
        """
        count = len(creatures)
        x = np.fromiter((c.x for c in creatures), float, count)
        y = np.fromiter((c.y for c in creatures), float, count)
        heading = np.fromiter((c.heading for c in creatures), float, count)
        energy = np.fromiter((c.energy for c in creatures), float, count)

        sectors = np.zeros((count, self._sector_count))
        half_fov = self._fov / 2

        if world.foods:
            food_x = np.fromiter((f.x for f in world.foods), float, len(world.foods))
            food_y = np.fromiter((f.y for f in world.foods), float, len(world.foods))

            dx = food_x[None, :] - x[:, None]
            dy = food_y[None, :] - y[:, None]
            distance = np.hypot(dx, dy)

            rel_angle = np.arctan2(dy, dx) - heading[:, None]
            rel_angle = (rel_angle + np.pi) % (2 * np.pi) - np.pi

            visible = (distance <= self._vision_range) & (
                np.abs(rel_angle) <= half_fov
            )
            wedge = np.minimum(
                ((rel_angle + half_fov) / self._fov * self._sector_count).astype(int),
                self._sector_count - 1,
            )
            intensity = 1.0 - distance / self._vision_range

            for index in range(self._sector_count):
                in_wedge = visible & (wedge == index)
                # Nothing visible in a wedge leaves the 0.0 floor, which
                # is what the scalar path's silence looks like too.
                sectors[:, index] = np.where(in_wedge, intensity, 0.0).max(axis=1)

        return np.concatenate(
            (
                sectors,
                wall_proximity_ahead_all(
                    world, x, y, heading, self._vision_range
                )[:, None],
                (energy / config.ENERGY_MAX)[:, None],
                np.ones((count, 1)),
            ),
            axis=1,
        )


class EntitySenses(ABC):
    """
    Abstract base class for set-of-entities sensor suites.

    A different contract from Senses: sense() returns
    (entities, strengths, extras), where entities is a list of
    fixed-width egocentric tuples — one per perceived entity, any count
    including zero — strengths weights each entity's contribution to
    the pool, and extras is a fixed vector of self-referential inputs.
    Pair only with a set-pooling brain (SetBrainSpec); flat brain specs
    can't consume a set and will fail loudly at assembly.

    Why strengths exist
    ===================

    A set brain's encoder is a single layer: it *adds* its input
    channels. So a distance channel inside the tuple can tell a lane
    "there is nearness here", but it cannot make distance *weight* the
    bearing — that needs a multiplication the encoder has no way to
    express, and once entities are summed the correlation is gone for
    good. Without a weight, the pooled needle points at the centroid of
    everything in view, a far entity pulling exactly as hard as a near
    one.

    strengths supplies that missing multiplication: the brain scales
    each entity's encoded features by its strength before pooling. It
    also subsumes visibility — strength 0 is exactly "not there" —
    which is why an entity at the edge of vision fades out instead of
    popping.

    One instance is shared by every creature of a species, so
    implementations must be stateless: parameters set in __init__ only.
    """

    @property
    @abstractmethod
    def tuple_width(self) -> int:
        """Number of floats in each entity tuple."""

    @property
    @abstractmethod
    def extras_count(self) -> int:
        """Number of floats in the extras vector."""

    def sense_all(self, world: "World", creatures: list["Creature"]):
        """
        Perceive on behalf of a whole population, in spawn order.

        See Senses.sense_all — same contract, set-shaped payload. The
        default is a list of the per-creature (entities, extras) pairs
        sense() returns; a vectorized suite may return whatever its
        paired brain batch understands instead.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: A payload for the species' BrainBatch
        """
        return [self.sense(world, creature) for creature in creatures]

    @abstractmethod
    def sense(
        self, world: "World", creature: "Creature"
    ) -> tuple[list[list[float]], list[float]]:
        """
        Perceive the world as a set of entity tuples plus extras.

        :param world: The world to perceive
        :type world: World
        :param creature: The perceiving creature
        :type creature: Creature
        :returns: (entity tuples, extras vector)
        :rtype: tuple[list[list[float]], list[float]]
        """


class EntityVision(EntitySenses):
    """
    Egocentric entity vision for set-pooling brains.

    Every entity within vision range (and inside the field of view,
    when one is set) is serialized as one tuple, relative to the
    creature's own position and heading:

        [sin(rel_bearing), cos(rel_bearing), proximity, kind]

    where proximity is 1.0 at zero distance fading linearly to 0.0 at
    vision range, and kind is the entity's kind_tag(). No aggregation
    happens here — every visible entity is reported individually, and
    the paired SetBrain's evolved encoder decides what matters.

    Extras (3, or 4 with proprioception): wall proximity straight
    ahead, energy fraction, own speed if max_speed is set, and a
    constant bias of 1.0.

    Perceives two entity streams: every food pellet, and every other
    creature (self excluded), each tagged with its kind.

    sense() is the readable reference; sense_all() computes the same
    thing for the whole population in a handful of array operations and
    is what the World actually calls. Their agreement is pinned by
    test_set_brain.py.
    """

    def __init__(
        self,
        vision_range: float,
        fov_degrees: float | None = None,
        max_speed: float | None = None,
    ) -> None:
        """
        Initialize the vision.

        :param vision_range: Distance at which proximity fades to zero
        :type vision_range: float
        :param fov_degrees: Total field of view centered on heading;
                            None means omnidirectional
        :type fov_degrees: float or None
        :param max_speed: Set to add a proprioceptive speed input,
                          normalized by this value — pair it with the
                          motors' top speed. None omits the channel.
                          Momentum motors want it (velocity cannot be
                          inferred from a thrust command); a recurrent
                          brain can integrate its own thrust instead.
        :type max_speed: float or None
        """
        self._vision_range = vision_range
        # Half-FOV of pi passes every wrapped relative bearing, so the
        # omnidirectional case needs no separate branch below.
        self._half_fov = (
            math.radians(fov_degrees) / 2 if fov_degrees is not None else math.pi
        )
        self._max_speed = max_speed

    @property
    def tuple_width(self) -> int:
        return 4

    @property
    def extras_count(self) -> int:
        return 4 if self._max_speed is not None else 3

    def sense(
        self, world: "World", creature: "Creature"
    ) -> tuple[list[list[float]], list[float]]:
        entities: list[list[float]] = []

        for food in world.foods:
            dx = food.x - creature.x
            dy = food.y - creature.y
            distance = math.hypot(dx, dy)
            if distance > self._vision_range:
                continue

            rel_angle = math.atan2(dy, dx) - creature.heading
            rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(rel_angle) > self._half_fov:
                continue

            entities.append([
                math.sin(rel_angle),
                math.cos(rel_angle),
                1.0 - distance / self._vision_range,
                FOOD_KIND,
            ])

        for other in world.creatures:
            if other is creature:
                continue
            dx = other.x - creature.x
            dy = other.y - creature.y
            distance = math.hypot(dx, dy)
            if distance > self._vision_range:
                continue

            rel_angle = math.atan2(dy, dx) - creature.heading
            rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(rel_angle) > self._half_fov:
                continue

            entities.append([
                math.sin(rel_angle),
                math.cos(rel_angle),
                1.0 - distance / self._vision_range,
                CREATURE_KIND,
            ])

        # Bias stays last, so adding the speed channel leaves the
        # channels before it where a speedless species already has them.
        extras = [
            wall_proximity_ahead(world, creature, self._vision_range),
            creature.energy / config.ENERGY_MAX,
        ]
        if self._max_speed is not None:
            extras.append(min(creature.speed / self._max_speed, 1.0))
        extras.append(1.0)

        return entities, extras

    def sense_all(
        self, world: "World", creatures: list["Creature"]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perceive for the whole population as arrays.

        Every creature-entity pair is serialized densely — shape
        (C, F, tuple_width) — alongside a (C, F) boolean visibility
        mask, rather than each creature's visible subset being filtered
        into a ragged list. Nothing is lost: the paired SetBrainBatch
        pools by summation, and zero is the identity for a sum, so
        masking a contribution to zero is arithmetically identical to
        never having included it. Filtering densely also costs less
        than filtering sparsely here, because the expense is Python
        overhead per entity, not the arithmetic.

        :param world: The world to perceive
        :type world: World
        :param creatures: Every creature of this species, in spawn order
        :type creatures: list[Creature]
        :returns: (entity tuples, visibility mask, extras) for SetBrainBatch
        :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
        """
        x = np.fromiter((c.x for c in creatures), float, len(creatures))
        y = np.fromiter((c.y for c in creatures), float, len(creatures))
        heading = np.fromiter((c.heading for c in creatures), float, len(creatures))
        energy = np.fromiter((c.energy for c in creatures), float, len(creatures))

        food_count = len(world.foods)
        food_x = np.fromiter((f.x for f in world.foods), float, food_count)
        food_y = np.fromiter((f.y for f in world.foods), float, food_count)

        # (C, F) geometry: every creature against every pellet.
        dx = food_x[None, :] - x[:, None]
        dy = food_y[None, :] - y[:, None]
        distance = np.hypot(dx, dy)

        rel_angle = np.arctan2(dy, dx) - heading[:, None]
        rel_angle = (rel_angle + np.pi) % (2 * np.pi) - np.pi

        visible = (distance <= self._vision_range) & (
            np.abs(rel_angle) <= self._half_fov
        )

        tuples = np.stack(
            (
                np.sin(rel_angle),
                np.cos(rel_angle),
                1.0 - distance / self._vision_range,
                np.full(distance.shape, FOOD_KIND),
            ),
            axis=-1,
        )

        # Other creatures join the same entity stack. Self-perception
        # is excluded with an identity mask on the (C, C) geometry.
        C = len(creatures)
        if C > 0:
            dx_c = x[None, :] - x[:, None]          # (C_obs, C_target)
            dy_c = y[None, :] - y[:, None]
            distance_c = np.hypot(dx_c, dy_c)

            rel_angle_c = np.arctan2(dy_c, dx_c) - heading[:, None]
            rel_angle_c = (rel_angle_c + np.pi) % (2 * np.pi) - np.pi

            eye = np.eye(C, dtype=bool)
            visible_c = (distance_c <= self._vision_range) & (
                np.abs(rel_angle_c) <= self._half_fov
            ) & ~eye

            tuples_c = np.stack(
                (
                    np.sin(rel_angle_c),
                    np.cos(rel_angle_c),
                    1.0 - distance_c / self._vision_range,
                    np.full(distance_c.shape, CREATURE_KIND),
                ),
                axis=-1,
            )
        else:
            tuples_c = np.empty((C, 0, 4), dtype=float)
            visible_c = np.empty((C, 0), dtype=bool)

        tuples = np.concatenate((tuples, tuples_c), axis=1)
        visible = np.concatenate((visible, visible_c), axis=1)

        channels = [
            wall_proximity_ahead_all(world, x, y, heading, self._vision_range),
            energy / config.ENERGY_MAX,
        ]
        if self._max_speed is not None:
            speed = np.fromiter((c.speed for c in creatures), float, len(creatures))
            channels.append(np.minimum(speed / self._max_speed, 1.0))
        channels.append(np.ones(len(creatures)))

        return tuples, visible, np.stack(channels, axis=-1)
