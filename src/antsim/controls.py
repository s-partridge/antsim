"""
Keyboard controls for the running simulation.

TimeControls is a GameElement that owns input handling for simulation
speed, keeping pygame and key codes out of World so the simulation
stays a pure model.

Classes:
    TimeControls: Adjusts World.time_scale from the keyboard
"""

import pygame

from beatclicker.engine.game_element import GameElement

from antsim import config
from antsim.world import World


class TimeControls(GameElement):
    """
    Keyboard control for fast-forward speed.

    = (or keypad +) doubles World.time_scale up to TIME_SCALE_MAX;
    - (or keypad -) halves it down to 1. Never updates — it only
    participates in event routing.
    """

    def __init__(self, world: World) -> None:
        """
        Initialize the controls.

        :param world: The world whose time scale to adjust
        :type world: World
        """
        super().__init__(name="TimeControls", updatable=False)
        self._world = world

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
                self._world.time_scale = min(
                    self._world.time_scale * 2, config.TIME_SCALE_MAX
                )
                return True
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self._world.time_scale = max(self._world.time_scale // 2, 1)
                return True
        return False
