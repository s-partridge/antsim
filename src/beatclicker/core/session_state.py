"""
Session state for BeatClicker.

This module contains the SessionState class, which holds runtime data
that is not saved between sessions. This state resets each time the
game is launched.

Classes:
- SessionState: Runtime session data (not persisted)
"""


class SessionState:
    """
    Runtime session state that resets on each launch.

    Contains transient data that should not persist between sessions.
    This is in contrast to PlayerState which is saved to disk.

    Currently minimal - may be expanded in future phases to track
    session-specific statistics, temporary buffs, or other runtime data.
    """

    def __init__(self) -> None:
        """
        Initialize session state with default values.
        """
        pass

    def reset(self) -> None:
        """
        Reset all session state to initial values.

        Called when starting a new session or resetting the game.
        """
        pass
