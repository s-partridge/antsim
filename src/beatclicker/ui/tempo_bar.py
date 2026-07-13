"""
Tempo bar component for BeatClicker.

This module provides the TempoBar component which displays a
scrolling timeline with beats approaching from the right.

Classes:
- TempoBar: Scrolling beat timeline with timing windows
"""

from typing import List, Tuple, Callable

import pygame

from beatclicker.core import Beat
from beatclicker.engine.widgets.readonly_view import ReadOnlyView
from beatclicker.engine.widgets.widgets import COLOR_ACCENT_PRIMARY, COLOR_ACCENT_SECONDARY, COLOR_TEXT
from beatclicker.engine.widgets.widget import Z_CONTENT


# Colors for timing zones
COLOR_PERFECT_ZONE = (255, 215, 0)  # Gold for perfect
COLOR_GOOD_ZONE = (100, 180, 100)   # Green for good
COLOR_BEAT_MARKER = (200, 200, 220) # Light color for beat markers

# Default number of beats visible on the timeline
DEFAULT_BEATS_VISIBLE = 2.0

# Target position (fraction from left edge where beats "land")
TARGET_POSITION = 0.15


class TempoBar(ReadOnlyView):
    """
    Scrolling timeline showing beats approaching from the right.

    Multiple beats are visible on the timeline, traveling right to left.
    The target zone is positioned on the left side where beats "land".
    Scroll speed (beats visible) is adjustable.

    :ivar position: The (x, y) position of the bar
    :vartype position: Tuple[int, int]
    :ivar width: The bar width in pixels
    :vartype width: int
    :ivar height: The bar height in pixels
    :vartype height: int
    :ivar get_beats: Function returning list of active Beat objects
    :vartype get_beats: Callable[[], List[Beat]]
    :ivar get_beat_interval: Function returning beat interval in milliseconds
    :vartype get_beat_interval: Callable[[], float]
    :ivar get_early_window: Function returning early window size in ms
    :vartype get_early_window: Callable[[], float]
    :ivar get_late_window: Function returning late window size in ms
    :vartype get_late_window: Callable[[], float]
    :ivar get_perfect_window: Function returning perfect window size in ms
    :vartype get_perfect_window: Callable[[], float]
    :ivar beats_visible: How many beats fit on the timeline (scroll speed)
    :vartype beats_visible: float
    :ivar track_color: The track background color
    :vartype track_color: Tuple[int, int, int]
    :ivar marker_color: The marker color
    :vartype marker_color: Tuple[int, int, int]
    """

    def __init__(self, position: Tuple[int, int],
                 width: int, height: int,
                 get_beats: Callable[[], List[Beat]],
                 get_beat_interval: Callable[[], float],
                 get_early_window: Callable[[], float],
                 get_late_window: Callable[[], float],
                 get_perfect_window: Callable[[], float],
                 beats_visible: float = DEFAULT_BEATS_VISIBLE,
                 track_color: Tuple[int, int, int] = COLOR_ACCENT_SECONDARY,
                 marker_color: Tuple[int, int, int] = COLOR_ACCENT_PRIMARY,
                 z_index: int = Z_CONTENT) -> None:
        """
        Initialize the tempo bar.

        :param position: The (x, y) position of the bar
        :type position: Tuple[int, int]
        :param width: The bar width in pixels
        :type width: int
        :param height: The bar height in pixels
        :type height: int
        :param get_beats: Function returning list of active Beat objects
        :type get_beats: Callable[[], List[Beat]]
        :param get_beat_interval: Function returning beat interval in ms
        :type get_beat_interval: Callable[[], float]
        :param get_early_window: Function returning early window size in ms
        :type get_early_window: Callable[[], float]
        :param get_late_window: Function returning late window size in ms
        :type get_late_window: Callable[[], float]
        :param get_perfect_window: Function returning perfect window size in ms
        :type get_perfect_window: Callable[[], float]
        :param beats_visible: Number of beats visible on timeline. Defaults to 2.0.
        :type beats_visible: float
        :param track_color: The track background color.
        :type track_color: Tuple[int, int, int]
        :param marker_color: The marker color.
        :type marker_color: Tuple[int, int, int]
        :param z_index: Render order. Defaults to Z_CONTENT.
        :type z_index: int
        """
        super().__init__(z_index)
        self.position = position
        self.width = width
        self.height = height
        self.get_beats = get_beats
        self.get_beat_interval = get_beat_interval
        self.get_early_window = get_early_window
        self.get_late_window = get_late_window
        self.get_perfect_window = get_perfect_window
        self.beats_visible = beats_visible
        self.track_color = track_color
        self.marker_color = marker_color

    def set_beats_visible(self, beats_visible: float) -> None:
        """
        Set the scroll speed (beats visible on timeline).

        Lower values = faster scrolling, fewer beats visible.
        Higher values = slower scrolling, more beats visible.

        :param beats_visible: Number of beats visible
        :type beats_visible: float
        """
        self.beats_visible = max(0.5, beats_visible)

    def get_beats_visible(self) -> float:
        """
        Return the current scroll speed setting.

        :returns: Number of beats visible on timeline
        :rtype: float
        """
        return self.beats_visible

    def paint(self, surface: pygame.Surface) -> None:
        """
        Render the tempo bar.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        """
        x, y = self.position
        beats = self.get_beats()
        beat_interval_ms = self.get_beat_interval()
        early_window_ms = self.get_early_window()
        late_window_ms = self.get_late_window()
        perfect_window_ms = self.get_perfect_window()

        # Calculate pixels per millisecond (same scale as beat markers)
        ms_visible = self.beats_visible * beat_interval_ms
        pixels_per_ms = self.width / ms_visible

        # Draw track background
        track_rect = pygame.Rect(x, y, self.width, self.height)
        pygame.draw.rect(surface, self.track_color, track_rect)

        # Calculate target position in pixels
        target_x = x + int(TARGET_POSITION * self.width)

        # Draw timing zones around the target
        self._draw_timing_zones(
            surface=surface, bar_y=y, target_x=target_x, pixels_per_ms=pixels_per_ms,
            early_window_ms=early_window_ms, late_window_ms=late_window_ms,
            perfect_window_ms=perfect_window_ms
        )

        # Draw beat markers from actual Beat objects
        self._draw_beat_markers(surface, x, y, target_x, beats, beat_interval_ms)

        # Draw target line
        pygame.draw.line(
            surface, COLOR_TEXT,
            (target_x, y - 4), (target_x, y + self.height + 4), 2
        )

        # Draw track border
        pygame.draw.rect(surface, self.marker_color, track_rect, 2)

    def _draw_timing_zones(self, surface: pygame.Surface, bar_y: int, target_x: int,
                           pixels_per_ms: float, early_window_ms: float, late_window_ms: float,
                           perfect_window_ms: float) -> None:
        """
        Draw the timing zones around the target position.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        :param bar_y: Bar y position
        :type bar_y: int
        :param target_x: Target x position in pixels
        :type target_x: int
        :param pixels_per_ms: Pixels per millisecond
        :type pixels_per_ms: float
        :param early_window_ms: Early window size in milliseconds
        :type early_window_ms: float
        :param late_window_ms: Late window size in milliseconds
        :type late_window_ms: float
        :param perfect_window_ms: Perfect window size in milliseconds
        :type perfect_window_ms: float
        """
        # Convert milliseconds to pixel offsets
        early_px = early_window_ms * pixels_per_ms
        late_px = late_window_ms * pixels_per_ms
        perfect_px = perfect_window_ms * pixels_per_ms

        # Draw early good zone (right of target, from perfect edge to early edge)
        early_zone_left = target_x + int(perfect_px)
        early_zone_right = target_x + int(early_px)
        self._draw_zone_pixels(surface, bar_y, early_zone_left, early_zone_right, COLOR_GOOD_ZONE, 60)

        # Draw perfect zone (around target, ± perfect_window_ms)
        perfect_left = target_x - int(perfect_px)
        perfect_right = target_x + int(perfect_px)
        self._draw_zone_pixels(surface, bar_y, perfect_left, perfect_right, COLOR_PERFECT_ZONE, 100)

        # Draw late good zone (left of target, from late edge to perfect edge)
        late_zone_left = target_x - int(late_px)
        late_zone_right = target_x - int(perfect_px)
        self._draw_zone_pixels(surface, bar_y, late_zone_left, late_zone_right, COLOR_GOOD_ZONE, 60)

    def _draw_zone_pixels(self, surface: pygame.Surface, bar_y: int, left_x: int, right_x: int,
                          color: Tuple[int, int, int], alpha: int) -> None:
        """
        Draw a timing zone given pixel coordinates.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        :param bar_y: Bar y position
        :type bar_y: int
        :param left_x: Left edge x position
        :type left_x: int
        :param right_x: Right edge x position
        :type right_x: int
        :param color: Zone color RGB
        :type color: Tuple[int, int, int]
        :param alpha: Transparency (0-255)
        :type alpha: int
        """
        # Clamp to bar bounds
        bar_left = self.position[0]
        bar_right = self.position[0] + self.width

        left_x = max(bar_left, min(bar_right, left_x))
        right_x = max(bar_left, min(bar_right, right_x))

        zone_width = right_x - left_x
        if zone_width <= 0:
            return

        zone_surface = pygame.Surface((zone_width, self.height), pygame.SRCALPHA)
        zone_surface.fill((*color, alpha))
        surface.blit(zone_surface, (left_x, bar_y))

    def _draw_beat_markers(self, surface: pygame.Surface, bar_x: int, bar_y: int, target_x: int,
                           beats: List[Beat], beat_interval_ms: float) -> None:
        """
        Draw markers for visible beats on the timeline.

        Each beat is drawn at its actual position based on time_until_center_ms.
        Beats travel right to left toward the target.

        :param surface: The PyGame surface to render to
        :type surface: pygame.Surface
        :param bar_x: Bar x position
        :type bar_x: int
        :param bar_y: Bar y position
        :type bar_y: int
        :param target_x: Target x position in pixels
        :type target_x: int
        :param beats: List of active Beat objects
        :type beats: List[Beat]
        :param beat_interval_ms: Time between beats in milliseconds
        :type beat_interval_ms: float
        """
        bar_right = bar_x + self.width
        marker_width = 4

        # Calculate pixels per millisecond based on beats_visible
        # beats_visible beats should span the full width
        ms_visible = self.beats_visible * beat_interval_ms
        pixels_per_ms = self.width / ms_visible

        for beat in beats:
            # Calculate x position: target is at time 0, positive time is to the right
            offset_px = beat.time_until_center_ms * pixels_per_ms
            marker_x = target_x + offset_px

            # Skip if outside visible area
            if marker_x < bar_x - marker_width or marker_x > bar_right + marker_width:
                continue

            # Draw the beat marker
            marker_rect = pygame.Rect(
                int(marker_x) - marker_width // 2,
                bar_y - 2,
                marker_width,
                self.height + 4
            )
            pygame.draw.rect(surface, COLOR_BEAT_MARKER, marker_rect)
