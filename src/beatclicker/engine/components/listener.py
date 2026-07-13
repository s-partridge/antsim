"""
Event subscription component.

Listener wraps EventDispatcher subscription and tracks all subscriptions
internally. On tear_down(), it automatically unsubscribes from all channels,
preventing dangling references.

Classes:
    Listener: Component that subscribes to channels
"""

from typing import Callable, Any

from beatclicker.engine.component import Component
from beatclicker.engine.systems.event_dispatcher import EventDispatcher


class Listener(Component):
    """
    Component that subscribes to event channels.

    Tracks all subscriptions internally and automatically unsubscribes
    on tear_down(). This prevents dangling references when the owner
    is destroyed.

    Instance Variables
    ==================

    :ivar _dispatcher: The event dispatcher to subscribe through
    :vartype _dispatcher: EventDispatcher
    :ivar _subscriptions: List of (channel, subscription_id) tuples
    :vartype _subscriptions: list[tuple[str, int]]
    """

    def __init__(self, dispatcher: EventDispatcher) -> None:
        """
        Initialize the listener.

        :param dispatcher: The event dispatcher to subscribe through
        :type dispatcher: EventDispatcher
        """
        self._dispatcher: EventDispatcher = dispatcher
        self._subscriptions: list[tuple[str, int]] = []

    def subscribe(self, channel: str, callback: Callable[..., Any]) -> None:
        """
        Subscribe a callback to a channel.

        The subscription is tracked and will be automatically removed
        when tear_down() is called.

        :param channel: Name of the channel to subscribe to
        :type channel: str
        :param callback: Function to call when events are published
        :type callback: Callable
        """
        subscription_id = self._dispatcher.subscribe(channel, callback)
        self._subscriptions.append((channel, subscription_id))

    def tear_down(self) -> None:
        """
        Unsubscribe from all channels.

        Automatically called when the owner is destroyed.
        """
        for channel, subscription_id in self._subscriptions:
            self._dispatcher.unsubscribe(channel, subscription_id)
        self._subscriptions.clear()
