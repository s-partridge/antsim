"""
BeatClicker game mode.

This module contains BCGameMode, the concrete GameMode implementation for
BeatClicker. It owns all game elements — managers, controllers, and the
root UI context — and manages their lifecycle within the game session.

Classes:
    BCGameMode: Concrete GameMode for the BeatClicker gameplay session
"""

from typing import Dict, Optional

from beatclicker.core import config
from beatclicker.core.catalog import load_catalog
from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.core.save_manager import SaveManager
from beatclicker.core.music_controller import MusicController
from beatclicker.core.store import Store
from beatclicker.core.chain_tracker import ChainTracker
from beatclicker.core.player_controller import PlayerController
from beatclicker.core.game_hud_context import GameHUDContext
from beatclicker.core.store_context import StoreContext
from beatclicker.core.menu_context import MenuContext
from beatclicker.core.root_ui_context import RootUIContext
from beatclicker.engine import engine
from beatclicker.engine.game_mode import GameMode
from beatclicker.engine.systems.window_system import WindowSystem


# Game settings
DEFAULT_BPM = 120.0


class BCGameMode(GameMode):
    """
    Concrete GameMode for the BeatClicker gameplay session.

    Owns and manages all game elements: managers (MusicController, Store,
    ChainTracker), controllers (PlayerController), and the root UI context
    (RootUIContext). All game logic and rendering are encapsulated here.

    State and Data
    ==============

    :ivar catalog: Static instrument definitions.
    :vartype catalog: Dict[str, Instrument]
    :ivar player_state: Persistent player data (notes, inventory, calibration).
    :vartype player_state: PlayerState
    :ivar save_manager: Handles saving and loading player state.
    :vartype save_manager: SaveManager

    Managers
    ========

    :ivar music_controller: Beat timing and pattern coordination.
    :vartype music_controller: MusicController
    :ivar store: Instrument pricing and purchase transactions.
    :vartype store: Store
    :ivar chain_tracker: Consecutive click chain and multiplier.
    :vartype chain_tracker: ChainTracker

    Controllers
    ===========

    :ivar player_controller: User input handling.
    :vartype player_controller: PlayerController

    UI
    ==

    :ivar root_ui_context: Background context, parent of all UI sub-contexts.
    :vartype root_ui_context: RootUIContext
    """

    def __init__(self, catalog: Optional[Dict[str, Instrument]] = None) -> None:
        """
        Initialize the game mode with an optional pre-loaded catalog.

        If catalog is not provided, it is loaded from config in _on_enter().

        :param catalog: Pre-loaded instrument catalog, or None to load lazily.
        :type catalog: Dict[str, Instrument] or None
        """
        super().__init__()
        self._initial_catalog: Optional[Dict[str, Instrument]] = catalog

    def _on_enter(self) -> None:
        """
        Create and register all game elements for the gameplay session.

        Initializes player state, loads save data, creates all managers,
        controllers, and WidgetContexts, and registers them with the mode.
        """
        # Static data and persistent state
        self.catalog: Dict[str, Instrument] = (
            self._initial_catalog if self._initial_catalog is not None
            else load_catalog()
        )
        self.player_state = PlayerState()
        self.save_manager = SaveManager(self.player_state)
        self.save_manager.load(config.DEFAULT_SAVE_PATH)

        # Managers and controllers
        self.music_controller = MusicController(
            bpm=DEFAULT_BPM,
            calibration_offset=self.player_state.calibration_offset
        )
        self.store = Store(self.player_state, self.catalog)
        self.chain_tracker = ChainTracker()
        self.player_controller = PlayerController(
            self.player_state,
            self.music_controller,
            self.chain_tracker,
            self.catalog
        )

        self.register_element(self.music_controller)
        self.register_element(self.store)
        self.register_element(self.chain_tracker)
        self.register_element(self.player_controller)

        # Widget contexts
        window_system: WindowSystem = engine.get_system_by_name("WindowSystem")
        width = window_system.width
        height = window_system.height

        game_hud_context = GameHUDContext(
            player_state=self.player_state,
            catalog=self.catalog,
            music_controller=self.music_controller,
            player_controller=self.player_controller,
            width=width,
            height=height
        )
        store_context = StoreContext(
            catalog=self.catalog,
            player_state=self.player_state,
            store=self.store,
            width=width,
            height=height
        )
        menu_context = MenuContext(
            music_controller=self.music_controller,
            player_state=self.player_state,
            on_save=self._on_menu_save,
            on_load=self._on_menu_load,
            get_scroll=game_hud_context.get_scroll,
            set_scroll=game_hud_context.set_scroll,
            width=width,
            height=height
        )

        # Build root context; add children in reverse z-order for correct
        # event routing (highest z-index context receives events first)
        self.root_ui_context = RootUIContext(width=width, height=height)
        self.root_ui_context.add_child(menu_context)
        self.root_ui_context.add_child(store_context)
        self.root_ui_context.add_child(game_hud_context)

        self.register_element(self.root_ui_context)

    def _on_exit(self) -> None:
        """
        Save player state before the session ends.
        """
        self.save_manager.save(config.DEFAULT_SAVE_PATH)

    def _on_menu_save(self) -> None:
        """
        Handle save button click from the menu.
        """
        self.save_manager.save(config.DEFAULT_SAVE_PATH)

    def _on_menu_load(self) -> None:
        """
        Handle load button click from the menu.
        """
        self.save_manager.load(config.DEFAULT_SAVE_PATH)
        self.music_controller.set_offset(self.player_state.calibration_offset)
