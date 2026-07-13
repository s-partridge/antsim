"""
Calibration panel component for BeatClicker.

This module provides a debug/testing panel with controls for
tempo, timing offset, and scroll speed adjustment.

Classes:
- CalibrationPanel: Panel with tempo, offset, and scroll speed controls
"""

from typing import Tuple, Callable

import pygame

from beatclicker.engine.widgets.widgets import (
    Panel, Button, Label,
    COLOR_PANEL_BG, COLOR_TEXT, COLOR_ACCENT_SECONDARY
)
from beatclicker.engine.widgets.widget import Z_PANEL


# Adjustment increments
BPM_INCREMENT = 10.0
OFFSET_INCREMENT = 10.0
SCROLL_INCREMENT = 0.5

# BPM limits
BPM_MIN = 60.0
BPM_MAX = 240.0

# Offset limits (milliseconds)
OFFSET_MIN = -200.0
OFFSET_MAX = 200.0

# Scroll speed limits (beats visible)
SCROLL_MIN = 1.0
SCROLL_MAX = 5.0


class CalibrationPanel(Panel):
    """
    Debug panel with tempo, offset, and scroll speed controls.

    Provides +/- buttons for adjusting BPM, calibration offset,
    and scroll speed, with labels showing current values.

    :ivar get_bpm: Function returning current BPM
    :vartype get_bpm: Callable[[], float]
    :ivar set_bpm: Function to set BPM
    :vartype set_bpm: Callable[[float], None]
    :ivar get_offset: Function returning current offset in ms
    :vartype get_offset: Callable[[], float]
    :ivar set_offset: Function to set offset in ms
    :vartype set_offset: Callable[[float], None]
    :ivar get_scroll: Function returning current scroll speed
    :vartype get_scroll: Callable[[], float]
    :ivar set_scroll: Function to set scroll speed
    :vartype set_scroll: Callable[[float], None]
    """

    def __init__(self, position: Tuple[int, int],
                 width: int, height: int,
                 get_bpm: Callable[[], float],
                 set_bpm: Callable[[float], None],
                 get_offset: Callable[[], float],
                 set_offset: Callable[[float], None],
                 get_scroll: Callable[[], float],
                 set_scroll: Callable[[float], None],
                 z_index: int = Z_PANEL) -> None:
        """
        Initialize the calibration panel.

        :param position: The (x, y) position of the panel
        :type position: Tuple[int, int]
        :param width: The panel width in pixels
        :type width: int
        :param height: The panel height in pixels
        :type height: int
        :param get_bpm: Function returning current BPM
        :type get_bpm: Callable[[], float]
        :param set_bpm: Function to set BPM
        :type set_bpm: Callable[[float], None]
        :param get_offset: Function returning current offset in ms
        :type get_offset: Callable[[], float]
        :param set_offset: Function to set offset in ms
        :type set_offset: Callable[[float], None]
        :param get_scroll: Function returning scroll speed (beats visible)
        :type get_scroll: Callable[[], float]
        :param set_scroll: Function to set scroll speed
        :type set_scroll: Callable[[float], None]
        :param z_index: Render order. Defaults to Z_PANEL.
        :type z_index: int
        """
        super().__init__(
            position=position,
            width=width,
            height=height,
            bg_color=COLOR_PANEL_BG,
            border_color=COLOR_ACCENT_SECONDARY,
            border_width=1,
            z_index=z_index
        )
        self.get_bpm = get_bpm
        self.set_bpm = set_bpm
        self.get_offset = get_offset
        self.set_offset = set_offset
        self.get_scroll = get_scroll
        self.set_scroll = set_scroll

        self._set_up_components()

    def _set_up_components(self) -> None:
        """
        Create the panel's internal components.
        """
        x, y = self.position
        button_width = 30
        button_height = 25

        # Header
        self.header_label = Label(
            position=(x + 10, y + 8),
            text="Settings",
            font_size=20,
            color=COLOR_TEXT
        )
        self.add_child(self.header_label)

        # BPM controls
        bpm_row_y = y + 35
        self.bpm_label = Label(
            position=(x + 10, bpm_row_y + 3),
            text="BPM:",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.bpm_label)

        self.bpm_minus_button = Button(
            position=(x + 55, bpm_row_y),
            width=button_width,
            height=button_height,
            text="-",
            on_click=self._decrease_bpm,
            font_size=18
        )
        self.add_child(self.bpm_minus_button)

        self.bpm_value_label = Label(
            position=(x + 93, y + 38),
            text="0",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.bpm_value_label)

        self.bpm_plus_button = Button(
            position=(x + 130, bpm_row_y),
            width=button_width,
            height=button_height,
            text="+",
            on_click=self._increase_bpm,
            font_size=18
        )
        self.add_child(self.bpm_plus_button)

        # Offset controls
        offset_row_y = y + 65
        self.offset_label = Label(
            position=(x + 10, offset_row_y + 3),
            text="Offset:",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.offset_label)

        self.offset_minus_button = Button(
            position=(x + 55, offset_row_y),
            width=button_width,
            height=button_height,
            text="-",
            on_click=self._decrease_offset,
            font_size=18
        )
        self.add_child(self.offset_minus_button)

        self.offset_value_label = Label(
            position=(x + 88, y + 68),
            text="0ms",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.offset_value_label)

        self.offset_plus_button = Button(
            position=(x + 130, offset_row_y),
            width=button_width,
            height=button_height,
            text="+",
            on_click=self._increase_offset,
            font_size=18
        )
        self.add_child(self.offset_plus_button)

        # Scroll speed controls
        scroll_row_y = y + 95
        self.scroll_label = Label(
            position=(x + 10, scroll_row_y + 3),
            text="Speed:",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.scroll_label)

        self.scroll_minus_button = Button(
            position=(x + 55, scroll_row_y),
            width=button_width,
            height=button_height,
            text="-",
            on_click=self._decrease_scroll,
            font_size=18
        )
        self.add_child(self.scroll_minus_button)

        self.scroll_value_label = Label(
            position=(x + 93, y + 98),
            text="0.0",
            font_size=18,
            color=COLOR_TEXT
        )
        self.add_child(self.scroll_value_label)

        self.scroll_plus_button = Button(
            position=(x + 130, scroll_row_y),
            width=button_width,
            height=button_height,
            text="+",
            on_click=self._increase_scroll,
            font_size=18
        )
        self.add_child(self.scroll_plus_button)

    def _increase_bpm(self) -> None:
        """
        Increase BPM by the increment amount.
        """
        new_bpm = min(self.get_bpm() + BPM_INCREMENT, BPM_MAX)
        self.set_bpm(new_bpm)

    def _decrease_bpm(self) -> None:
        """
        Decrease BPM by the increment amount.
        """
        new_bpm = max(self.get_bpm() - BPM_INCREMENT, BPM_MIN)
        self.set_bpm(new_bpm)

    def _increase_offset(self) -> None:
        """
        Increase offset by the increment amount.
        """
        new_offset = min(self.get_offset() + OFFSET_INCREMENT, OFFSET_MAX)
        self.set_offset(new_offset)

    def _decrease_offset(self) -> None:
        """
        Decrease offset by the increment amount.
        """
        new_offset = max(self.get_offset() - OFFSET_INCREMENT, OFFSET_MIN)
        self.set_offset(new_offset)

    def _increase_scroll(self) -> None:
        """
        Increase scroll speed (more beats visible, slower movement).
        """
        new_scroll = min(self.get_scroll() + SCROLL_INCREMENT, SCROLL_MAX)
        self.set_scroll(new_scroll)

    def _decrease_scroll(self) -> None:
        """
        Decrease scroll speed (fewer beats visible, faster movement).
        """
        new_scroll = max(self.get_scroll() - SCROLL_INCREMENT, SCROLL_MIN)
        self.set_scroll(new_scroll)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a PyGame event, routing to children.

        :param event: The PyGame event to process
        :type event: pygame.event.Event
        :returns: True if event was consumed
        :rtype: bool
        """
        # Container handles event routing to children
        return super().handle_event(event)

    def update(self, dt: float) -> None:
        """
        Update the panel, refreshing value labels from getters.

        :param dt: Delta time in seconds since last frame
        :type dt: float
        """
        # Update value labels
        self.bpm_value_label.set_text(f"{int(self.get_bpm())}")
        self.offset_value_label.set_text(f"{int(self.get_offset())}ms")
        self.scroll_value_label.set_text(f"{self.get_scroll():.1f}")

        # Update children
        super().update(dt)
