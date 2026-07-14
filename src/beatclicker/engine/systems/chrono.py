"""
Chrono timing system for the game engine.

This system abstracts all timing concerns, hiding the underlying
timing implementation (currently pygame.Clock) behind a clean interface.

As well as per-frame delta time, Chrono is the authority for optional
fixed-timestep scheduling: it owns the fixed step size and a time-scale
multiplier, and reports how many fixed sub-steps the engine should run
each frame. Fixed stepping is disabled by default (zero sub-steps), so
games that only need frame-rate updates are unaffected.

Classes:
- Chrono: Timing system for delta time, frame limiting, and fixed-step
  scheduling
"""

import pygame

from beatclicker.engine.system import System


class Chrono(System):
    """
    Timing system providing delta time measurement and frame limiting.

    Abstracts timing implementation to avoid exposing pygame references
    outside the engine. Currently uses pygame.Clock internally.

    TODO: Consider replacing pygame.Clock with time.perf_counter() for
    higher precision timing (pygame.Clock.tick() returns int milliseconds,
    which loses sub-millisecond precision critical for rhythm games).

    Fixed-timestep scheduling
    =========================

    When enabled via enable_fixed_step(), Chrono reports a fixed number
    of sub-steps per frame — pending_fixed_steps() returns time_scale,
    each advancing the simulation by fixed_dt. This is deterministic
    fast-forward (behavior is independent of frame rate; time_scale
    controls speed), not real-time accumulation. A time_scale of 0
    pauses the simulation while rendering continues. An accumulator-
    based real-time variant could live here later without changing the
    engine loop that consumes pending_fixed_steps().

    :ivar _clock: Internal pygame clock
    :vartype _clock: pygame.time.Clock
    :ivar _fixed_dt: Fixed sub-step size in seconds, or None if disabled
    :vartype _fixed_dt: float or None
    :ivar _time_scale: Fixed sub-steps to run per frame when enabled
    :vartype _time_scale: int
    """

    def __init__(self, name: str | None = None) -> None:
        """
        Initialize the chrono system.

        :param name: Human-readable name. Defaults to "Chrono".
        :type name: str or None
        """
        super().__init__(name)
        self._clock: pygame.time.Clock | None = None
        self._fixed_dt: float | None = None
        self._time_scale: int = 1

    def _on_set_up(self) -> None:
        """Initialize the pygame clock."""
        self._clock = pygame.time.Clock()

    def tick(self, target_fps: int = 0) -> float:
        """
        Advance one frame, optionally limiting to target FPS.

        Returns the time elapsed since the last tick in seconds (float).
        If target_fps > 0, sleeps to limit frame rate.

        :param target_fps: Target frames per second (0 = uncapped). Defaults to 0.
        :type target_fps: int
        :returns: Delta time in seconds
        :rtype: float
        """
        if self._clock is None:
            return 0.0

        # pygame.Clock.tick() returns int milliseconds - convert to seconds
        return float(self._clock.tick(target_fps)) / 1000.0

    def enable_fixed_step(self, fixed_dt: float) -> None:
        """
        Enable fixed-timestep sub-updates of the given size.

        Until this is called, fixed stepping is disabled and
        pending_fixed_steps() returns 0, so the engine's fixed-update
        phase is a no-op.

        :param fixed_dt: Simulated time each fixed sub-step advances, in
                         seconds (e.g. 1/60)
        :type fixed_dt: float
        :raises ValueError: If fixed_dt is not positive
        """
        if fixed_dt <= 0.0:
            raise ValueError(f"fixed_dt must be positive, got {fixed_dt}")
        self._fixed_dt = fixed_dt

    @property
    def fixed_step_enabled(self) -> bool:
        """Whether fixed-timestep scheduling is active."""
        return self._fixed_dt is not None

    @property
    def fixed_dt(self) -> float:
        """
        The fixed sub-step size in seconds.

        :raises RuntimeError: If fixed stepping has not been enabled
        """
        if self._fixed_dt is None:
            raise RuntimeError("Fixed stepping not enabled; call enable_fixed_step()")
        return self._fixed_dt

    @property
    def time_scale(self) -> int:
        """Fixed sub-steps run per frame (fast-forward multiplier; 0 pauses)."""
        return self._time_scale

    @time_scale.setter
    def time_scale(self, value: int) -> None:
        """
        Set the fast-forward multiplier.

        Clamped to a floor of 0 (a pause); no ceiling is imposed here —
        callers apply their own upper bound as policy.

        :param value: Desired sub-steps per frame
        :type value: int
        """
        self._time_scale = max(0, value)

    def pending_fixed_steps(self) -> int:
        """
        Number of fixed sub-steps the engine should run this frame.

        Zero when fixed stepping is disabled or time_scale is 0.

        :returns: Sub-step count for this frame
        :rtype: int
        """
        if self._fixed_dt is None:
            return 0
        return self._time_scale

    def _on_tear_down(self) -> None:
        """Release timing resources."""
        self._clock = None
