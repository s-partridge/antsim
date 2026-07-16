"""
Fitness policies: how a creature's trial is scored for selection.

A FitnessPolicy turns a finished creature into one number, as a
species axis parallel to motors or crossover (the fitness field in
species.py). Policies are stateless — one instance is shared — and
read only the counters Creature accumulates during a trial (food
eaten, time alive, and the energy accounting), so any policy composes
with any body or brain.

Parent selection is tournament-based, so only the *ranking* a policy
induces matters: choosing a policy changes what is selected for,
never how strongly selection squeezes.

Trial length: policies receive trial_seconds and the rate-style
policies normalize by it, so their numbers stay comparable when
GENERATION_SECONDS changes. FoodTotal (the default, and the original
formula) does not — its numbers scale with trial length. Switching
policies never changes genome length, so existing saves stay valid;
the fitness CSV's numbers change meaning, though, exactly as a trial
length change does.

Classes:
    FitnessPolicy: ABC for trial scoring
    FoodTotal: food x weight + survival seconds (the original formula)
    FoodRate: food per trial second — FoodTotal's appetite, made
              trial-length invariant
    AbsorbedRate: energy banked per trial second — FoodRate with the
                  full-tank discount
    MeanEnergy: average energy held across the trial
    Thrift: survival fraction x energy conversion efficiency
    Grouping: survival-gated company under the R/(R+d) kernel
    Spacing: survival-gated dispersal — the same kernel's complement
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from antsim.creature import Creature


class FitnessPolicy(ABC):
    """
    Abstract base class for fitness policies.

    Implementations must be stateless: parameters set in __init__ only.
    """

    @abstractmethod
    def score(self, creature: "Creature", trial_seconds: float) -> float:
        """
        Score one creature's finished trial.

        :param creature: The creature, with its trial counters final
        :type creature: Creature
        :param trial_seconds: The trial's full length in seconds
        :type trial_seconds: float
        :returns: The fitness value selection will rank by
        :rtype: float
        """


class FoodTotal(FitnessPolicy):
    """
    The original formula: food dominates, survival time provides a
    gentle gradient so early random populations still have something
    to climb. Numbers scale with trial length.
    """

    def __init__(self, food_weight: float = 100.0) -> None:
        """
        :param food_weight: Points per pellet eaten
        :type food_weight: float
        """
        self._food_weight = food_weight

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return creature.food_eaten * self._food_weight + creature.time_alive


class FoodRate(FitnessPolicy):
    """
    Pellets per trial second: the same appetite as FoodTotal, made
    trial-length invariant. No survival term — dying early costs
    eating time, which is its own penalty.
    """

    def __init__(self, food_weight: float = 100.0) -> None:
        """
        :param food_weight: Scale factor, for readable magnitudes
        :type food_weight: float
        """
        self._food_weight = food_weight

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return creature.food_eaten / trial_seconds * self._food_weight


class AbsorbedRate(FitnessPolicy):
    """
    Energy banked per trial second.

    FoodRate with the full-tank discount: only the part of each meal
    that fit under ENERGY_MAX counts, so pointless eating at the cap
    scores nothing. Unlike MeanEnergy this has no ceiling (more useful
    intake always scores more) and no dead zone at the start (any
    accidental meal outranks doing nothing), so the selection gradient
    exists from generation 0 to the top of the leaderboard.

    Known bias: it pays for turnover — spending energy makes room to
    bank more — so fast-moving heavy eaters are favored over frugal
    ones. The quadratic movement cost is the counterweight.
    """

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return creature.energy_absorbed / trial_seconds


class MeanEnergy(FitnessPolicy):
    """
    Average energy held across the trial (dead time counts as zero).

    One number with no hand-tuned weights that rewards staying fed,
    continuously: frugal movement drains slower, timely eating refills,
    gorging at the cap adds nothing (energy can't exceed ENERGY_MAX),
    and dying early forfeits the rest of the trial's integral.
    """

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return creature.energy_integral / trial_seconds


def _survival_gate(
    creature: "Creature",
    trial_seconds: float,
    bonus: float,
    min_meals: float,
) -> float:
    """
    Lexicographic scoring in four tiers, bottom to top:

    - Freeloaders — survived without eating anything — score a flat
      0.0, below every casualty. Running out the clock on the starting
      tank is not survival, it's a slow death the trial was too short
      to show; rewarding it breeds statues.
    - Casualties score their survival time as a fraction of the trial,
      in (0, 1) — before anything real survives, living longer is the
      only gradient, and nothing dead reaches 1.
    - Survivors below the meal quota score 1 + food eaten: above every
      casualty, ranked by appetite, gradient pointing at food.
    - Fed survivors score 1 + min_meals + bonus — only they compete
      on style.

    Each tier's ceiling sits at the next tier's floor, so the ordering
    holds by construction at any trial length.

    :param creature: The creature, with its trial counters final
    :type creature: Creature
    :param trial_seconds: The trial's full length in seconds
    :type trial_seconds: float
    :param bonus: Non-negative style score for fed survivors only
    :type bonus: float
    :param min_meals: Pellets a survivor must have eaten to count as
                      earning its trial (fractional: shared pellets)
    :type min_meals: float
    :returns: The gated fitness value
    :rtype: float
    """
    if not creature.alive:
        return creature.time_alive / trial_seconds
    if creature.food_eaten <= 0.0:
        return 0.0
    if creature.food_eaten < min_meals:
        return 1.0 + creature.food_eaten
    return 1.0 + min_meals + bonus


def _balanced_bonus(food: float, style: float, food_weight: float) -> float:
    """
    Multiplicative bonus: food ** w x style ** (1 - w).

    A product structurally rewards balance where a weighted sum breeds
    specialists: either factor near zero collapses the whole bonus,
    and the marginal value of improving a factor is proportional to
    the strength of the *other* one — a genome maxed on style gains
    more from its next pellet than from more style, automatically.

    The exponents are unitless emphasis shares, not an exchange rate
    between pellets and proximity-seconds, so no retuning is needed
    when either measurement rescales. Only exponent *ratios* affect
    selection (ranking survives raising the product to any positive
    power); keeping them summing to 1 is a legibility convention.

    :param food: Pellets eaten per trial second — a rate, like the
                 style factor, so bonus magnitudes stay comparable
                 across trial lengths. (Ranking wouldn't care either
                 way: within a generation the divisor is shared, and
                 a product with fixed exponents is rank-invariant to
                 rescaling a factor.)
    :type food: float
    :param style: The policy's style measure (company or dispersal)
    :type style: float
    :param food_weight: Food's emphasis share, in [0, 1] — 0 is pure
                        style (the old behavior), 1 is pure food
    :type food_weight: float
    :returns: The balanced bonus
    :rtype: float
    """
    return food ** food_weight * style ** (1.0 - food_weight)


class Grouping(FitnessPolicy):
    """
    Earned survival first, then a balanced product of appetite and
    company: fed survivors rank by food ** w x company ** (1 - w),
    both factors time-averaged rates.

    Company is the time-averaged sum over living peers of R/(R+d)
    (R = NEIGHBOR_RADIUS): a peer weighs 1.0 at contact, 0.5 at R,
    fading toward zero with no cutoff. Gradient at every range —
    approaching a distant group pays from the first step — and crowd
    size matters: the sum, not the mean, so ten close companions beat
    one.

    The product is what keeps clustering honest. A pure company bonus
    breeds creatures that pay the meal quota and then huddle to their
    own detriment — above the quota, food's marginal value is exactly
    zero. Multiplying instead means the huddle's next pellet is always
    worth more than its next cuddle until the two are in balance.
    """

    def __init__(self, min_meals: float = 1.0, food_weight: float = 0.5) -> None:
        """
        :param min_meals: Pellets a survivor must eat before the
                          bonus applies at all
        :type min_meals: float
        :param food_weight: Food's emphasis share in the bonus, 0..1;
                            0 reproduces the pure-company behavior
        :type food_weight: float
        :raises ValueError: If food_weight is outside 0..1
        """
        if not 0.0 <= food_weight <= 1.0:
            raise ValueError(f"food_weight must be in 0..1, got {food_weight}")
        self._min_meals = min_meals
        self._food_weight = food_weight

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return _survival_gate(
            creature,
            trial_seconds,
            _balanced_bonus(
                creature.food_eaten / trial_seconds,
                creature.company_integral / trial_seconds,
                self._food_weight,
            ),
            self._min_meals,
        )


class Spacing(FitnessPolicy):
    """
    Earned survival first, then a balanced product of appetite and
    elbow room: fed survivors rank by food ** w x dispersal ** (1 - w),
    both factors time-averaged rates.

    Dispersal is the time-averaged mean over living peers of d/(R+d),
    the exact complement of Grouping's kernel, in [0, 1]. Every pixel
    of retreat from every peer pays, with the nearest peers dominating
    the penalty; the diminishing tail means huge distances buy little
    more than comfortable ones, so corner-camping barely outscores
    sensible spread — and the product keeps a camper's next pellet
    worth more than its next inch of retreat.
    """

    def __init__(self, min_meals: float = 1.0, food_weight: float = 0.5) -> None:
        """
        :param min_meals: Pellets a survivor must eat before the
                          bonus applies at all
        :type min_meals: float
        :param food_weight: Food's emphasis share in the bonus, 0..1;
                            0 reproduces the pure-dispersal behavior
        :type food_weight: float
        :raises ValueError: If food_weight is outside 0..1
        """
        if not 0.0 <= food_weight <= 1.0:
            raise ValueError(f"food_weight must be in 0..1, got {food_weight}")
        self._min_meals = min_meals
        self._food_weight = food_weight

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        return _survival_gate(
            creature,
            trial_seconds,
            _balanced_bonus(
                creature.food_eaten / trial_seconds,
                creature.dispersal_integral / trial_seconds,
                self._food_weight,
            ),
            self._min_meals,
        )


class Thrift(FitnessPolicy):
    """
    Survival fraction times energy conversion efficiency:

        (time_alive / trial_seconds) x (energy_absorbed / energy_spent)

    Selects for efficiency specialists. The absorbed numerator closes
    the torpor exploit — sitting still spends little but absorbs
    nothing, scoring exactly zero — and eating at a full tank absorbs
    nothing either, so wasteful meals don't count.
    """

    def score(self, creature: "Creature", trial_seconds: float) -> float:
        if creature.energy_spent <= 0.0:
            return 0.0
        efficiency = creature.energy_absorbed / creature.energy_spent
        return creature.time_alive / trial_seconds * efficiency
