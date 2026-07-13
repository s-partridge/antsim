"""
Pub/sub event system for decoupled communication.

The EventDispatcher provides named channels where publishers fire events
without knowing who's listening, and subscribers register for channels
without knowing who's publishing. This solves the dangling reference
problem: widgets don't hold references to actors, they subscribe to
event channels.

Classes:
    EventDispatcher: System providing pub/sub event channels
"""

import logging
from typing import Callable, Any

from beatclicker.engine.system import System

logger = logging.getLogger(__name__)


class EventDispatcher(System):
    """
    Pub/sub event system with named channels.

    Publishers call publish() to fire events on a channel. Subscribers
    call subscribe() to register a callback for a channel. When an event
    is published, all callbacks for that channel are invoked with the
    event data.

    Instance Variables
    ==================

    :ivar _channels: Mapping of channel names to subscriber callbacks
    :vartype _channels: dict[str, dict[int, Callable]]
    :ivar _next_id: Next subscription ID to assign
    :vartype _next_id: int
    """

    def __init__(self, name: str | None = None) -> None:
        """
        Initialize the event dispatcher.

        :param name: Human-readable name. Defaults to "EventDispatcher".
        :type name: str or None
        """
        super().__init__(name)
        self._channels: dict[str, dict[int, Callable[..., Any]]] = {}
        self._next_id: int = 0

    def subscribe(self, channel: str, callback: Callable[..., Any]) -> int:
        """
        Subscribe a callback to a channel.

        Creates the channel if it doesn't exist. Returns a subscription ID
        that can be used to unsubscribe later.

        :param channel: Name of the channel to subscribe to
        :type channel: str
        :param callback: Function to call when events are published
        :type callback: Callable
        :returns: Subscription ID for use with unsubscribe()
        :rtype: int
        """
        if channel not in self._channels:
            self._channels[channel] = {}

        subscription_id = self._next_id
        self._next_id += 1
        self._channels[channel][subscription_id] = callback
        return subscription_id

    def unsubscribe(self, channel: str, subscription_id: int) -> None:
        """
        Remove a subscription from a channel.

        Silently does nothing if the channel or subscription doesn't exist.

        :param channel: Name of the channel
        :type channel: str
        :param subscription_id: ID returned by subscribe()
        :type subscription_id: int
        """
        if channel in self._channels:
            self._channels[channel].pop(subscription_id, None)

    def publish(self, channel: str, **kwargs: Any) -> None:
        """
        Publish an event to a channel.

        Calls all subscribed callbacks with the provided keyword arguments.
        Logs a warning if the channel has no subscribers — this catches
        typos in channel names and wiring mistakes at the call site.

        :param channel: Name of the channel to publish to
        :type channel: str
        :param kwargs: Event data passed to all callbacks
        """
        if channel not in self._channels or not self._channels[channel]:
            logger.warning("Event published to channel %r with no subscribers", channel)
            return

        for callback in self._channels[channel].values():
            callback(**kwargs)
