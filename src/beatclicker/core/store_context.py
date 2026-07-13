"""
Store widget context for the BeatClicker gameplay session.

StoreContext owns the StorePanel and subscribes to notes_changed and
inventory_changed events to keep affordability and owned counts current.

Classes:
    StoreContext: WidgetContext for the instrument store panel
"""

from typing import Dict

from beatclicker.core.instrument import Instrument
from beatclicker.core.player_state import PlayerState
from beatclicker.core.store import Store
from beatclicker.engine.components.listener import Listener
from beatclicker.engine.widgets.widget import Z_PANEL
from beatclicker.engine.widgets.widget_context import WidgetContext
from beatclicker.ui.store_panel import StorePanel


class StoreContext(WidgetContext):
    """
    WidgetContext owning the instrument store panel.

    Subscribes to notes_changed and inventory_changed events, delegating
    display refresh to StorePanel._refresh_display().

    Instance Variables
    ==================

    :ivar store_panel: The instrument store display.
    :vartype store_panel: StorePanel
    """

    def __init__(
        self,
        catalog: Dict[str, Instrument],
        player_state: PlayerState,
        store: Store,
        width: int,
        height: int
    ) -> None:
        """
        Initialize the store context and build its widget subtree.

        :param catalog: Instrument catalog for display and pricing.
        :type catalog: Dict[str, Instrument]
        :param player_state: Player currency and inventory data.
        :type player_state: PlayerState
        :param store: Handles purchase transactions.
        :type store: Store
        :param width: Window width in pixels.
        :type width: int
        :param height: Window height in pixels.
        :type height: int
        """
        store_width = 250
        store_height = 400
        store_x = width - store_width - 20
        store_y = (height - store_height) // 2

        self.store_panel = StorePanel(
            position=(store_x, store_y),
            width=store_width,
            height=store_height,
            catalog=catalog,
            player_state=player_state,
            on_purchase=store.purchase,
            z_index=Z_PANEL
        )

        super().__init__(root=self.store_panel, z_index=Z_PANEL)

    def _on_context_enter(self) -> None:
        """
        Subscribe to notes_changed and inventory_changed events.
        """
        listener = Listener(self._dispatcher)
        self.add_component(listener)
        listener.subscribe("notes_changed", self._on_state_changed)
        listener.subscribe("inventory_changed", self._on_state_changed)

    def _on_state_changed(self, **kwargs) -> None:
        """
        Refresh the store panel when currency or inventory changes.

        :param kwargs: Event data (unused; display is refreshed from state).
        """
        self.store_panel._refresh_display()
