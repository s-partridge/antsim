"""
Reusable components for actors and widgets.

Components are composable pieces of functionality that attach to owners
(actors, widgets) via the add_component() pattern.

Classes:
    Broadcaster: Publishes events to channels
    Listener: Subscribes to channels and auto-unsubscribes on tear_down
"""

from beatclicker.engine.components.broadcaster import Broadcaster
from beatclicker.engine.components.listener import Listener

__all__ = ["Broadcaster", "Listener"]
