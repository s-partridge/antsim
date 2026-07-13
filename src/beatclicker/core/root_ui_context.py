"""
Root UI widget context for the BeatClicker gameplay session.

RootUIContext is the single WidgetContext registered directly with BCGameMode.
It renders the full-screen background and owns GameHUDContext, StoreContext,
and MenuContext as GameElement children, keeping BCGameMode's element list clean.

Child contexts are added by BCGameMode in reverse z-order so that the
GameElement event traversal reaches the highest-z contexts first.

Classes:
    RootUIContext: Full-screen background context, parent of all UI contexts
"""

from beatclicker.engine.widgets.widget import Z_BACKGROUND
from beatclicker.engine.widgets.widget_context import WidgetContext
from beatclicker.engine.widgets.widgets import Panel


# Background color matching the game's dark navy theme
COLOR_BACKGROUND = (26, 26, 46)  # #1a1a2e


class RootUIContext(WidgetContext):
    """
    Full-screen background WidgetContext, parent of all UI sub-contexts.

    Renders a solid background color and owns GameHUDContext, StoreContext,
    and MenuContext as GameElement children. The GameElement lifecycle
    (set_up, update, tear_down) cascades automatically into all child contexts.

    Instance Variables
    ==================

    :ivar background_panel: Full-screen background panel.
    :vartype background_panel: Panel
    """

    def __init__(self, width: int, height: int) -> None:
        """
        Initialize the root UI context with a full-screen background panel.

        :param width: Window width in pixels.
        :type width: int
        :param height: Window height in pixels.
        :type height: int
        """
        self.background_panel = Panel(
            position=(0, 0),
            width=width,
            height=height,
            bg_color=COLOR_BACKGROUND,
            border_color=None,
            z_index=Z_BACKGROUND
        )
        super().__init__(root=self.background_panel, z_index=Z_BACKGROUND)
