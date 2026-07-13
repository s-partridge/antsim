"""
Player controller for BeatClicker.

This module contains the PlayerController Actor, which handles user input
and coordinates with other actors to process player actions.

Classes:
- PlayerController: Actor managing user input and action routing
"""

from typing import Dict

from beatclicker.core.beat import Beat
from beatclicker.core.music_controller import MusicController
from beatclicker.core.chain_tracker import ChainTracker
from beatclicker.core.beat_tracker import ClickResult
from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine.components.listener import Listener
from beatclicker.engine import engine


# Notes awarded per click before multipliers
BASE_NOTES_PER_CLICK = 1

# Score multipliers for click quality
PERFECT_MULTIPLIER = 3.0
GOOD_MULTIPLIER = 2.0


class PlayerController(GameElement):
    """
    Actor managing user input and routing actions to other actors.

    The PlayerController receives user input (clicks, purchases, etc.) and
    coordinates with other actors (MusicController, ChainTracker) to process
    actions and update game state. Subscribes to beat_resolved to award idle
    income and trigger sound playback.

    :ivar player_state: Persistent player data
    :vartype player_state: PlayerState
    :ivar catalog: Static instrument definitions
    :vartype catalog: Dict[str, Instrument]
    :ivar broadcaster: Component for publishing notes_changed events
    :vartype broadcaster: Broadcaster or None
    :ivar listener: Component for subscribing to engine events
    :vartype listener: Listener or None
    :ivar music_controller: Actor managing beat timing and patterns
    :vartype music_controller: MusicController or None
    :ivar chain_tracker: Actor tracking combo chains
    :vartype chain_tracker: ChainTracker or None
    """

    def __init__(
        self,
        player_state: PlayerState,
        music_controller: MusicController,
        chain_tracker: ChainTracker,
        catalog: Dict[str, Instrument],
        name: str | None = None
    ) -> None:
        """
        Initialize the player controller.

        :param player_state: Player state for currency and inventory
        :type player_state: PlayerState
        :param music_controller: Actor responsible for managing music and timing events
        :type music_controller: MusicController
        :param chain_tracker: Actor responsible counting successive beats
        :type chain_tracker: ChainTracker
        :param catalog: Instrument catalog
        :type catalog: Dict[str, Instrument]
        :param name: Human-readable name. Defaults to "PlayerController".
        :type name: str or None
        """
        super().__init__(name)
        self.player_state = player_state
        self.catalog = catalog
        self.music_controller = music_controller
        self.chain_tracker = chain_tracker
        self.broadcaster: Broadcaster | None = None
        self.listener: Listener | None = None

    def _on_set_up(self) -> None:
        """
        Initialize after registration with the Engine.

        Creates Broadcaster and Listener components and subscribes to
        beat_resolved events.
        """
        dispatcher = engine.event_dispatcher
        self.broadcaster = Broadcaster(dispatcher)
        self.add_component(self.broadcaster)

        self.listener = Listener(dispatcher)
        self.add_component(self.listener)
        self.listener.subscribe("beat_resolved", self._on_beat_resolve)

    def handle_click(self) -> None:
        """
        Handle a player click on the beat icon.

        Evaluates timing via MusicController, updates the chain tracker,
        and awards notes based on click quality. PERFECT and GOOD clicks
        earn notes scaled by the current chain multiplier.
        """
        result = self.music_controller.evaluate_click()
        self.chain_tracker.on_click_result(result)

        if result == ClickResult.PERFECT:
            multiplier = PERFECT_MULTIPLIER * self.chain_tracker.get_multiplier()
            self.player_state.add_notes(BASE_NOTES_PER_CLICK, multiplier)
            self.broadcaster.publish("notes_changed", notes=self.player_state.notes)
        elif result == ClickResult.GOOD:
            multiplier = GOOD_MULTIPLIER * self.chain_tracker.get_multiplier()
            self.player_state.add_notes(BASE_NOTES_PER_CLICK, multiplier)
            self.broadcaster.publish("notes_changed", notes=self.player_state.notes)
        # EARLY, LATE, BLOCKED earn nothing

    def _on_beat_resolve(
        self,
        beat: Beat,
        had_successful_click: bool,
        had_wrong_click: bool,
        **kwargs
    ) -> None:
        """
        Handle beat_resolved event.

        Awards idle income if the player did not click wrong, updates the
        chain tracker based on click outcome, and triggers sound playback.

        :param beat: The resolved beat object
        :type beat: Beat
        :param had_successful_click: Whether a successful click occurred
        :type had_successful_click: bool
        :param had_wrong_click: Whether a wrong click occurred
        :type had_wrong_click: bool
        """
        idle_income = self.player_state.get_idle_income(self.catalog)
        if not had_wrong_click and idle_income > 0:
            self.player_state.add_notes(idle_income)
            self.broadcaster.publish("notes_changed", notes=self.player_state.notes)

        self.chain_tracker.on_beat_resolve(had_successful_click, had_wrong_click)

        self.music_controller.play_beat_sounds(beat, self.player_state.inventory)
