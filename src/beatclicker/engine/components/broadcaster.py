"""
Event publishing component.

Broadcaster is a thin wrapper around EventDispatcher that allows objects
to publish events without knowing about the dispatcher directly.

Classes:
    Broadcaster: Component that publishes events to channels
"""

from typing import Any

from beatclicker.engine.component import Component
from beatclicker.engine.systems.event_dispatcher import EventDispatcher


class Broadcaster(Component):
    """
    Component that publishes events to channels.

    Wraps EventDispatcher.publish() so owners can publish events without
    directly depending on the dispatcher.

    Instance Variables
    ==================

    :ivar _dispatcher: The event dispatcher to publish through
    :vartype _dispatcher: EventDispatcher
    """

    def __init__(self, dispatcher: EventDispatcher) -> None:
        """
        Initialize the broadcaster.

        :param dispatcher: The event dispatcher to publish through
        :type dispatcher: EventDispatcher
        """
        self._dispatcher: EventDispatcher = dispatcher

    def publish(self, channel: str, **kwargs: Any) -> None:
        """
        Publish an event to a channel.

        :param channel: Name of the channel to publish to
        :type channel: str
        :param kwargs: Event data passed to all subscribers
        """
        self._dispatcher.publish(channel, **kwargs)
