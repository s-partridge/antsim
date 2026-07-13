"""
Game engine infrastructure.

This package contains reusable engine components that could work for any game.
The engine manages systems (infrastructure) and an active GameMode (game
entities) through a central Engine singleton that runs the main loop.

Classes:
    Engine: Main loop runner with system registry and active GameMode
    System: ABC for infrastructure components
    GameElement: ABC for game entities with lifecycle and tree structure
    GameMode: ABC for game scenes that own GameElements
    Scaffold: ABC for bootstrapping the engine with game-specific configuration
    Component: Base for composable functionality
    Widget: ABC for UI elements
    WidgetContext: GameElement that owns and renders a Widget subtree

Entry Point:
    engine: Module-level Engine singleton

Subpackages:
    widgets: Widget hierarchy (Widget, Container, ReadOnlyView, Label, Panel, Button)
    systems: Engine systems (EventDispatcher, WindowSystem, AudioSystem)
    components: Composable functionality (Broadcaster, Listener)
"""

from beatclicker.engine.engine import Engine, engine
from beatclicker.engine.system import System
from beatclicker.engine.game_element import GameElement
from beatclicker.engine.game_mode import GameMode
from beatclicker.engine.scaffold import Scaffold
from beatclicker.engine.component import Component
from beatclicker.engine.widgets import Widget
from beatclicker.engine.widgets.widget_context import WidgetContext

__all__ = [
    "Engine",
    "engine",
    "System",
    "GameElement",
    "GameMode",
    "Scaffold",
    "Component",
    "Widget",
    "WidgetContext",
]
