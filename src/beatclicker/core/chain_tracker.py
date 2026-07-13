"""
Chain tracking for BeatClicker.

This module tracks consecutive successful clicks and calculates
the resulting multiplier bonus.

Classes:
- ChainTracker: Tracks click chains and calculates multipliers
"""

from beatclicker.core.beat_tracker import ClickResult
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine import engine


# Chain multiplier increment per successful click
CHAIN_MULTIPLIER_INCREMENT = 0.1

# Maximum chain multiplier bonus (4.0x = 30 clicks to max out)
CHAIN_MULTIPLIER_MAX = 4.0


class ChainTracker(GameElement):
    """
    Track consecutive successful clicks and calculate multiplier bonus.

    The chain builds with PERFECT and GOOD clicks. It breaks on wrong
    clicks or when a beat resolves without a successful click (unless
    grace counter permits).

    Publishes chain_changed events when chain or multiplier changes.

    :ivar chain: Current chain count (consecutive successful clicks)
    :vartype chain: int
    :ivar grace_max: Maximum missed beats before chain breaks
    :vartype grace_max: int
    :ivar grace_remaining: Remaining grace allowance
    :vartype grace_remaining: int
    :ivar multiplier_increment: Bonus multiplier per chain level
    :vartype multiplier_increment: float
    :ivar multiplier_max: Maximum total multiplier from chain
    :vartype multiplier_max: float
    :ivar broadcaster: Component for publishing chain_changed events
    :vartype broadcaster: Broadcaster
    """

    def __init__(self,
                 multiplier_increment: float = CHAIN_MULTIPLIER_INCREMENT,
                 multiplier_max: float = CHAIN_MULTIPLIER_MAX,
                 grace_max: int = 0,
                 name: str | None = None) -> None:
        """
        Initialize the chain tracker.

        :param multiplier_increment: Multiplier bonus per chain. Defaults to 0.1.
        :type multiplier_increment: float
        :param multiplier_max: Maximum chain multiplier. Defaults to 2.0.
        :type multiplier_max: float
        :param grace_max: Missed beats allowed before chain breaks. Defaults to 0.
        :type grace_max: int
        :param name: Human-readable name. Defaults to "ChainTracker".
        :type name: str or None
        """
        super().__init__(name)
        self.chain = 0
        self.multiplier_increment = multiplier_increment
        self.multiplier_max = multiplier_max
        self.grace_max = grace_max
        self.grace_remaining = grace_max
        self.broadcaster: Broadcaster | None = None

    def _on_set_up(self) -> None:
        """
        Initialize after registration with the Engine.

        Set up the broadcaster component for publishing chain_changed events.
        """
        dispatcher = engine.event_dispatcher
        self.broadcaster = Broadcaster(dispatcher)
        self.add_component(self.broadcaster)

    def on_click_result(self, result: ClickResult) -> None:
        """
        Update chain on a successful click result.

        Only PERFECT and GOOD clicks affect the chain here. Chain
        breaking is handled by on_beat_resolve.

        :param result: The click timing result
        :type result: ClickResult
        """
        if result == ClickResult.PERFECT or result == ClickResult.GOOD:
            self.chain += 1
            self.grace_remaining = self.grace_max
            self._publish_chain_changed()

    def on_beat_resolve(self, had_successful_click: bool,
                        had_wrong_click: bool) -> None:
        """
        Handle beat resolution.

        Update chain based on click outcome. Wrong clicks break chain.
        No click consumes grace or breaks chain.

        :param had_successful_click: Whether a successful click occurred
        :type had_successful_click: bool
        :param had_wrong_click: Whether a wrong click occurred
        :type had_wrong_click: bool
        """
        if had_wrong_click:
            self.chain = 0
            self.grace_remaining = self.grace_max
            self._publish_chain_changed()
        elif not had_successful_click:
            # No click - consume grace or break chain
            if self.chain > 0:
                if self.grace_remaining > 0:
                    self.grace_remaining -= 1
                else:
                    self.chain = 0
                    self._publish_chain_changed()

    def get_chain(self) -> int:
        """
        Return the current chain count.

        :returns: Number of consecutive successful clicks
        :rtype: int
        """
        return self.chain

    def get_multiplier(self) -> float:
        """
        Calculate the current chain multiplier.

        The multiplier starts at 1.0 and increases by the increment
        for each chain level, up to the maximum.

        :returns: Current chain multiplier (1.0 to multiplier_max)
        :rtype: float
        """
        bonus = self.chain * self.multiplier_increment
        return min(1.0 + bonus, self.multiplier_max)

    def get_grace_remaining(self) -> int:
        """
        Return remaining grace allowance.

        :returns: Number of missed beats still allowed
        :rtype: int
        """
        return self.grace_remaining

    def set_grace_max(self, grace_max: int) -> None:
        """
        Set the maximum grace allowance.

        :param grace_max: New maximum missed beats allowed
        :type grace_max: int
        """
        self.grace_max = grace_max
        if self.grace_remaining > grace_max:
            self.grace_remaining = grace_max

    def reset(self) -> None:
        """
        Reset the chain and grace to initial state.
        """
        self.chain = 0
        self.grace_remaining = self.grace_max
        self._publish_chain_changed()

    def _publish_chain_changed(self) -> None:
        """
        Publish chain_changed event with current chain and multiplier values.

        Does nothing if broadcaster is not yet initialized.
        """
        if self.broadcaster is not None:
            self.broadcaster.publish(
                "chain_changed",
                chain=self.chain,
                multiplier=self.get_multiplier()
            )
