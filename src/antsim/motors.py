"""
Motor models: how brain outputs become movement.

A Motors implementation consumes the brain's output vector and applies
movement to the creature, returning the effort spent (0..1) so the
world can charge movement energy. Different organisms can carry
different motor models; the brain's output layer is sized from
output_count.

Classes:
    Motors: ABC for motor models
    DirectDrive: Outputs set velocity directly (the original model)
    MomentumDrive: Thrust accelerates against drag; braking is a skill
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from antsim.creature import Creature


class Motors(ABC):
    """
    Abstract base class for motor models.

    Implementations declare how many brain outputs they consume and
    apply one tick of movement. Position clamping to world bounds is
    the World's job, not the motors'.

    One instance is shared by every creature of an organism, so
    implementations must be stateless: parameters set in __init__ only.
    Per-creature motion state (like current speed) lives on the
    Creature itself — see MomentumDrive's use of creature.speed.
    """

    @property
    @abstractmethod
    def output_count(self) -> int:
        """Number of brain outputs apply() consumes."""

    @abstractmethod
    def apply(self, creature: "Creature", outputs: list[float], dt: float) -> float:
        """
        Apply one tick of movement to a creature.

        :param creature: The creature to move
        :type creature: Creature
        :param outputs: Brain output vector (tanh activations, -1..1 each)
        :type outputs: list[float]
        :param dt: Simulated time for this tick in seconds
        :type dt: float
        :returns: Effort spent this tick, 0..1, used for energy drain
        :rtype: float
        """


class DirectDrive(Motors):
    """
    The original motor model: outputs set velocity directly.

    Output 0 is turn (-1..1, scaled by turn_rate); output 1 is thrust
    (remapped to 0..1, scaled by max_speed). No momentum — releasing
    thrust stops instantly.
    """

    def __init__(self, max_speed: float, turn_rate: float) -> None:
        """
        Initialize the drive.

        :param max_speed: Speed at full thrust in px/s
        :type max_speed: float
        :param turn_rate: Turn speed at full turn output in rad/s
        :type turn_rate: float
        """
        self._max_speed = max_speed
        self._turn_rate = turn_rate

    @property
    def output_count(self) -> int:
        return 2

    def apply(self, creature: "Creature", outputs: list[float], dt: float) -> float:
        turn = outputs[0]
        thrust = (outputs[1] + 1.0) / 2.0

        creature.heading += turn * self._turn_rate * dt
        creature.speed = thrust * self._max_speed
        creature.x += math.cos(creature.heading) * creature.speed * dt
        creature.y += math.sin(creature.heading) * creature.speed * dt
        return thrust


class MomentumDrive(Motors):
    """
    Momentum-based motors: thrust accelerates, drag decelerates.

    Speed persists between ticks (creature.speed), so approach planning
    and braking become learnable skills. Steady-state top speed at full
    thrust is accel / drag.

    Turn authority optionally degrades with speed: at top speed the
    effective turn rate is scaled by (1 - speed_turn_penalty). Pass 0.0
    for ground creatures that stay nimble at any speed.
    """

    def __init__(
        self,
        max_speed: float,
        accel: float,
        drag: float,
        turn_rate: float,
        speed_turn_penalty: float,
    ) -> None:
        """
        Initialize the drive.

        :param max_speed: Hard speed cap in px/s (steady state is
                          accel / drag; keep the cap at or above it)
        :type max_speed: float
        :param accel: Acceleration at full thrust in px/s^2
        :type accel: float
        :param drag: Fractional speed lost per second
        :type drag: float
        :param turn_rate: Turn speed at full turn output and zero
                          speed, in rad/s
        :type turn_rate: float
        :param speed_turn_penalty: Fraction of turn authority lost at
                                   top speed, 0..1 (0 = no penalty)
        :type speed_turn_penalty: float
        """
        self._max_speed = max_speed
        self._accel = accel
        self._drag = drag
        self._turn_rate = turn_rate
        self._speed_turn_penalty = speed_turn_penalty

    @property
    def output_count(self) -> int:
        return 2

    def apply(self, creature: "Creature", outputs: list[float], dt: float) -> float:
        turn = outputs[0]
        thrust = (outputs[1] + 1.0) / 2.0

        creature.speed += thrust * self._accel * dt
        creature.speed -= creature.speed * self._drag * dt
        creature.speed = max(0.0, min(creature.speed, self._max_speed))

        authority = 1.0 - self._speed_turn_penalty * (
            creature.speed / self._max_speed
        )
        creature.heading += turn * self._turn_rate * authority * dt

        creature.x += math.cos(creature.heading) * creature.speed * dt
        creature.y += math.sin(creature.heading) * creature.speed * dt
        return thrust
