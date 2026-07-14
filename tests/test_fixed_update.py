"""Tests for the fixed-timestep update cascade and Chrono scheduling."""

import pytest

from beatclicker.engine.game_element import GameElement
from beatclicker.engine.game_mode import GameMode
from beatclicker.engine.systems.chrono import Chrono

FIXED_DT = 1.0 / 60.0


class RecordingElement(GameElement):
    """Element that records every hook invocation it receives."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fixed_calls: list[float] = []
        self.frame_calls: list[float] = []

    def _on_fixed_update(self, dt: float) -> None:
        self.fixed_calls.append(dt)

    def _on_update(self, dt: float) -> None:
        self.frame_calls.append(dt)


def test_fixed_update_cascades_to_children():
    parent = RecordingElement()
    child = RecordingElement()
    parent.add_child(child)

    parent.fixed_update(FIXED_DT)

    assert parent.fixed_calls == [FIXED_DT]
    assert child.fixed_calls == [FIXED_DT]


def test_fixed_update_skips_inactive_subtree():
    parent = RecordingElement(active=False)
    child = RecordingElement()
    parent.add_child(child)

    parent.fixed_update(FIXED_DT)

    assert parent.fixed_calls == []
    assert child.fixed_calls == []


def test_fixed_update_respects_updatable_but_still_recurses():
    """Mirrors update() semantics: updatable=False skips the hook only."""
    parent = RecordingElement(updatable=False)
    child = RecordingElement()
    parent.add_child(child)

    parent.fixed_update(FIXED_DT)

    assert parent.fixed_calls == []
    assert child.fixed_calls == [FIXED_DT]


def test_fixed_and_frame_updates_are_independent():
    element = RecordingElement()

    element.fixed_update(FIXED_DT)
    assert element.frame_calls == []

    element.update(0.02)
    assert element.fixed_calls == [FIXED_DT]
    assert element.frame_calls == [0.02]


def test_default_fixed_hook_is_a_no_op():
    """Elements that never override _on_fixed_update are unaffected."""

    class PlainElement(GameElement):
        pass

    element = PlainElement()
    element.fixed_update(FIXED_DT)  # must not raise


def test_game_mode_drives_all_elements():
    mode = GameMode()
    first = RecordingElement()
    second = RecordingElement()
    mode.register_element(first)
    mode.register_element(second)

    mode.fixed_update(FIXED_DT)

    assert first.fixed_calls == [FIXED_DT]
    assert second.fixed_calls == [FIXED_DT]


def test_chrono_fixed_stepping_disabled_by_default():
    chrono = Chrono()

    assert not chrono.fixed_step_enabled
    assert chrono.pending_fixed_steps() == 0
    with pytest.raises(RuntimeError):
        chrono.fixed_dt


def test_chrono_enable_fixed_step():
    chrono = Chrono()
    chrono.enable_fixed_step(FIXED_DT)

    assert chrono.fixed_step_enabled
    assert chrono.fixed_dt == FIXED_DT
    assert chrono.pending_fixed_steps() == 1  # default time_scale


def test_chrono_rejects_non_positive_fixed_dt():
    chrono = Chrono()
    with pytest.raises(ValueError):
        chrono.enable_fixed_step(0.0)


def test_chrono_time_scale_sets_step_count():
    chrono = Chrono()
    chrono.enable_fixed_step(FIXED_DT)
    chrono.time_scale = 8

    assert chrono.pending_fixed_steps() == 8


def test_chrono_time_scale_zero_pauses():
    chrono = Chrono()
    chrono.enable_fixed_step(FIXED_DT)
    chrono.time_scale = 0

    assert chrono.pending_fixed_steps() == 0


def test_chrono_time_scale_clamps_negative_to_zero():
    chrono = Chrono()
    chrono.enable_fixed_step(FIXED_DT)
    chrono.time_scale = -5

    assert chrono.time_scale == 0
