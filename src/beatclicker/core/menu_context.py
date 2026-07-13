"""
Menu widget context for the BeatClicker gameplay session.

MenuContext owns the MenuTab and CalibrationPanel. MenuTab provides save/load
controls; CalibrationPanel provides BPM, offset, and scroll speed adjustment.

Classes:
    MenuContext: WidgetContext for the menu tab and calibration panel
"""

from typing import Callable

from beatclicker.core.music_controller import MusicController
from beatclicker.core.player_state import PlayerState
from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.widget import Z_MENU, Z_CONTENT
from beatclicker.engine.widgets.widget_context import WidgetContext
from beatclicker.ui.menu_tab import MenuTab
from beatclicker.ui.calibration_panel import CalibrationPanel


class MenuContext(WidgetContext):
    """
    WidgetContext owning the MenuTab and CalibrationPanel.

    MenuTab provides hamburger-menu access to save and load actions.
    CalibrationPanel provides BPM, timing offset, and scroll speed controls.

    Instance Variables
    ==================

    :ivar menu_tab: Hamburger menu button with dropdown.
    :vartype menu_tab: MenuTab
    :ivar calibration_panel: Debug controls for BPM, offset, and scroll.
    :vartype calibration_panel: CalibrationPanel
    """

    def __init__(
        self,
        music_controller: MusicController,
        player_state: PlayerState,
        on_save: Callable[[], None],
        on_load: Callable[[], None],
        get_scroll: Callable[[], float],
        set_scroll: Callable[[float], None],
        width: int,
        height: int
    ) -> None:
        """
        Initialize the menu context and build its widget subtree.

        :param music_controller: Provides BPM and offset get/set access.
        :type music_controller: MusicController
        :param player_state: Provides calibration offset storage.
        :type player_state: PlayerState
        :param on_save: Callback invoked when Save is clicked.
        :type on_save: Callable[[], None]
        :param on_load: Callback invoked when Load is clicked.
        :type on_load: Callable[[], None]
        :param get_scroll: Returns the current scroll speed (beats visible).
        :type get_scroll: Callable[[], float]
        :param set_scroll: Sets the scroll speed (beats visible).
        :type set_scroll: Callable[[float], None]
        :param width: Window width in pixels.
        :type width: int
        :param height: Window height in pixels.
        :type height: int
        """
        self._music_controller = music_controller
        self._player_state = player_state

        root = Container()

        self.menu_tab = MenuTab(
            position=(width - 60, 20),
            on_save=on_save,
            on_load=on_load,
            z_index=Z_MENU
        )
        root.add_child(self.menu_tab)

        self.calibration_panel = CalibrationPanel(
            position=(20, height - 140),
            width=170,
            height=130,
            get_bpm=music_controller.get_bpm,
            set_bpm=music_controller.set_bpm,
            get_offset=music_controller.get_offset,
            set_offset=self._set_calibration_offset,
            get_scroll=get_scroll,
            set_scroll=set_scroll,
            z_index=Z_CONTENT
        )
        root.add_child(self.calibration_panel)

        super().__init__(root=root, z_index=Z_MENU)

    def _set_calibration_offset(self, offset_ms: float) -> None:
        """
        Set calibration offset on both the music controller and player state.

        :param offset_ms: Calibration offset in milliseconds.
        :type offset_ms: float
        """
        self._music_controller.set_offset(offset_ms)
        self._player_state.calibration_offset = offset_ms
