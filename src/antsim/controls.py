"""
Keyboard controls for the running simulation.

TimeControls is a GameElement that owns input handling for simulation
speed, keeping pygame and key codes out of the simulation model. It
adjusts the fast-forward multiplier on the engine's Chrono, which
schedules how many fixed-update steps run each frame.

Classes:
    TimeControls: Adjusts Chrono.time_scale from the keyboard
"""

import pygame

from beatclicker.engine.game_element import GameElement
from beatclicker.engine.systems.chrono import Chrono

from antsim import config


class TimeControls(GameElement):
    """
    Keyboard control for fast-forward speed.

    = (or keypad +) doubles Chrono.time_scale up to TIME_SCALE_MAX;
    - (or keypad -) halves it down to 1. Never updates — it only
    participates in event routing.
    """

    def __init__(self, chrono: Chrono) -> None:
        """
        Initialize the controls.

        :param chrono: The timing system whose time scale to adjust
        :type chrono: Chrono
        """
        super().__init__(name="TimeControls", updatable=False)
        self._chrono = chrono

    def _on_handle_event(self, event: object) -> bool:
        """
        Adjust fast-forward speed: = doubles time scale, - halves it.

        :param event: A PyGame event object
        :type event: pygame.event.Event
        :returns: True if the event was consumed
        :rtype: bool
        """
        if isinstance(event, pygame.event.Event) and event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                self._chrono.time_scale = min(
                    self._chrono.time_scale * 2, config.TIME_SCALE_MAX
                )
                return True
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self._chrono.time_scale = max(self._chrono.time_scale // 2, 1)
                return True
        return False
