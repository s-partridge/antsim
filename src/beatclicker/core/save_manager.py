"""
Save/load management for BeatClicker.

This module handles serialization and deserialization of player state
to JSON format for persistent saves.

Classes:
    SaveManager: Handles saving and loading player state
"""

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from beatclicker.core.player_state import PlayerState


SAVE_VERSION = 1


class SaveManager:
    """
    Handle saving and loading player state.

    Serializes PlayerState to JSON and restores it on load.

    :ivar player_state: Reference to the player state
    :vartype player_state: PlayerState
    """

    def __init__(self, player_state: "PlayerState") -> None:
        """
        Initialize the save manager with a reference to player state.

        :param player_state: The player state to save/restore
        :type player_state: PlayerState
        """
        self.player_state = player_state

    def save(self, file_path: str) -> bool:
        """
        Save current player state to a file.

        :param file_path: Path to the save file
        :type file_path: str
        :returns: True if save succeeded, False otherwise
        :rtype: bool
        """
        save_data = {
            "version": SAVE_VERSION,
            "player": self.player_state.to_dict()
        }

        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(save_data, f, indent=2)
            return True
        except (IOError, OSError):
            return False

    def load(self, file_path: str) -> bool:
        """
        Load player state from a file.

        :param file_path: Path to the save file
        :type file_path: str
        :returns: True if load succeeded, False if file not found or invalid
        :rtype: bool
        """
        if not os.path.exists(file_path):
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                save_data = json.load(f)
        except (IOError, OSError, json.JSONDecodeError):
            return False

        # Reject saves from future versions
        version = save_data.get("version", 1)
        if version > SAVE_VERSION:
            raise ValueError(
                f"Save file version {version} is newer than supported version {SAVE_VERSION}"
            )

        player_data = save_data.get("player", {})

        # Apply with defaults for missing fields
        self.player_state.notes = player_data.get("notes", 0)
        self.player_state.inventory = player_data.get("inventory", {})
        self.player_state.calibration_offset = player_data.get("calibration_offset", 0.0)

        return True
