"""
HUD widget context for the BeatClicker gameplay session.

GameHUDContext owns the main gameplay HUD: the beat icon, currency
display, chain display, and tempo bar. It subscribes to notes_changed
and chain_changed events to keep the currency and chain displays current.

Classes:
    GameHUDContext: WidgetContext for the main gameplay HUD
"""

from typing import Dict, Tuple

from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.core.music_controller import MusicController
from beatclicker.core.player_controller import PlayerController
from beatclicker.engine.components.listener import Listener
from beatclicker.engine.widgets.container import Container
from beatclicker.engine.widgets.widget import Z_CONTENT
from beatclicker.engine.widgets.widget_context import WidgetContext
from beatclicker.ui.beat_icon import BeatIcon
from beatclicker.ui.chain_display import ChainDisplay
from beatclicker.ui.currency_display import CurrencyDisplay
from beatclicker.ui.tempo_bar import TempoBar


class GameHUDContext(WidgetContext):
    """
    WidgetContext owning the main gameplay HUD widgets.

    Contains the BeatIcon, CurrencyDisplay, ChainDisplay, and TempoBar.
    Subscribes to notes_changed and chain_changed events to keep displays
    updated. Exposes scroll speed accessors for CalibrationPanel integration.

    Instance Variables
    ==================

    :ivar currency_display: Top-left note count and income display.
    :vartype currency_display: CurrencyDisplay
    :ivar beat_icon: Central clickable beat icon.
    :vartype beat_icon: BeatIcon
    :ivar chain_display: Chain count and multiplier display.
    :vartype chain_display: ChainDisplay
    :ivar tempo_bar: Scrolling beat timeline.
    :vartype tempo_bar: TempoBar
    """

    def __init__(
        self,
        player_state: PlayerState,
        catalog: Dict[str, Instrument],
        music_controller: MusicController,
        player_controller: PlayerController,
        width: int,
        height: int
    ) -> None:
        """
        Initialize the HUD context and build its widget subtree.

        :param player_state: Player currency and inventory data.
        :type player_state: PlayerState
        :param catalog: Instrument catalog for income calculation.
        :type catalog: Dict[str, Instrument]
        :param music_controller: Beat timing and window access.
        :type music_controller: MusicController
        :param player_controller: Provides the beat icon click handler.
        :type player_controller: PlayerController
        :param width: Window width in pixels.
        :type width: int
        :param height: Window height in pixels.
        :type height: int
        """
        self._music_controller = music_controller

        center_x = width // 2
        center_y = height // 2 - 40

        root = Container()

        self.currency_display = CurrencyDisplay(
            position=(20, 20),
            player_state=player_state,
            catalog=catalog,
            z_index=Z_CONTENT
        )
        root.add_child(self.currency_display)

        self.beat_icon = BeatIcon(
            position=(center_x, center_y),
            on_click=player_controller.handle_click,
            z_index=Z_CONTENT
        )
        root.add_child(self.beat_icon)

        self.chain_display = ChainDisplay(
            position=(center_x, center_y - 130),
            z_index=Z_CONTENT
        )
        root.add_child(self.chain_display)

        tempo_bar_width = 400
        tempo_bar_x = center_x - tempo_bar_width // 2
        tempo_bar_y = center_y + 120
        self.tempo_bar = TempoBar(
            position=(tempo_bar_x, tempo_bar_y),
            width=tempo_bar_width,
            height=20,
            get_beats=music_controller.get_beats,
            get_beat_interval=self._get_beat_interval,
            get_early_window=self._get_early_window,
            get_late_window=self._get_late_window,
            get_perfect_window=self._get_perfect_window,
            z_index=Z_CONTENT
        )
        root.add_child(self.tempo_bar)

        super().__init__(root=root, z_index=Z_CONTENT)

    def _on_context_enter(self) -> None:
        """
        Subscribe to notes_changed and chain_changed events.
        """
        listener = Listener(self._dispatcher)
        self.add_component(listener)
        listener.subscribe("notes_changed", self.currency_display._on_notes_changed)
        listener.subscribe("chain_changed", self.chain_display._on_chain_changed)

    def get_scroll(self) -> float:
        """
        Get the current scroll speed from the tempo bar.

        :returns: Number of beats visible on the timeline.
        :rtype: float
        """
        return self.tempo_bar.get_beats_visible()

    def set_scroll(self, beats_visible: float) -> None:
        """
        Set the scroll speed on the tempo bar.

        :param beats_visible: Number of beats to show on the timeline.
        :type beats_visible: float
        """
        self.tempo_bar.set_beats_visible(beats_visible)

    def _get_beat_interval(self) -> float:
        """
        Return the current beat interval from the music controller.

        :returns: Beat interval in seconds.
        :rtype: float
        """
        return self._music_controller.beat_interval

    def _get_early_window(self) -> float:
        """
        Return the early click window from the music controller.

        :returns: Early window in seconds.
        :rtype: float
        """
        return self._music_controller.early_window

    def _get_late_window(self) -> float:
        """
        Return the late click window from the music controller.

        :returns: Late window in seconds.
        :rtype: float
        """
        return self._music_controller.late_window

    def _get_perfect_window(self) -> float:
        """
        Return the perfect click window from the music controller.

        :returns: Perfect window in seconds.
        :rtype: float
        """
        return self._music_controller.perfect_window
