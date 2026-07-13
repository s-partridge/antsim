# BeatClicker Architecture

## Layer Overview

```
┌─────────────────────────────────────────────────────────┐
│                      Game (main.py)                     │
│         Owns core + UI, runs main loop, routes input    │
└─────────────────────────────────────────────────────────┘
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────┐
│      Core Layer         │     │       UI Layer          │
│  (No PyGame dependency) │     │   (PyGame components)   │
│                         │     │                         │
│  - BeatTracker          │────▶│  - TempoBar             │
│  - CurrencyManager      │     │  - BeatIcon             │
│  - ChainTracker         │     │  - CurrencyDisplay      │
│                         │     │  - FeedbackRenderer     │
└─────────────────────────┘     └─────────────────────────┘
```

## Design Principles

1. **Core is PyGame-agnostic**: Core classes have no PyGame imports. They can be unit tested without a display.

2. **UI subscribes to Core**: UI components receive core objects and read their state. Core emits events; UI listens.

3. **Input flows through Game**: Game receives PyGame events, translates them to core actions (e.g., "click at time T"), and core evaluates them.

4. **Time is injected**: Core components receive elapsed time as a parameter, not via pygame.time. This makes them deterministic and testable.

## Core Layer

### BeatTracker

Central timing authority. Manages:

- Current tempo (BPM)
- Beat phase (0.0 to 1.0 progress through current beat)
- Timing windows (Perfect: ±50ms, Good: ±100ms from beat center)
- Beat events (fires when a beat completes)

```python
class BeatTracker:
    def update(self, dt_ms: int) -> None
    def evaluate_click(self, click_time_ms: int) -> ClickResult
    def get_beat_phase(self) -> float  # 0.0 to 1.0
    def register_beat_listener(self, callback: Callable[[int], None]) -> None
```

`ClickResult` is an enum: `PERFECT`, `GOOD`, `EARLY`, `LATE`, `MISS`.

### ChainTracker

Tracks consecutive successful clicks:

- Increments on PERFECT/GOOD
- Resets on EARLY
- Unchanged on LATE/MISS (idle doesn't break chain, but doesn't build it)

```python
class ChainTracker:
    def on_click_result(self, result: ClickResult) -> None
    def get_chain(self) -> int
    def get_multiplier(self) -> float
```

### CurrencyManager

Tracks notes and calculates earnings:

```python
class CurrencyManager:
    def add_notes(self, amount: int, multiplier: float = 1.0) -> None
    def get_notes(self) -> int
    def spend_notes(self, amount: int) -> bool  # Returns False if insufficient
```

## UI Layer

UI components receive references to core objects and render based on their state.

### TempoBar

Reads `BeatTracker.get_beat_phase()` to position the marker. No longer manages its own timing.

### BeatIcon

Receives click events from Game. Triggers visual feedback based on `ClickResult` from core.

### FeedbackRenderer (new)

Renders "Perfect!", "Nice!" text callouts and particle effects. Listens to click results.

## Event Flow Example: Player Clicks

1. PyGame emits `MOUSEBUTTONDOWN`
2. `Game._handle_events()` detects click in BeatIcon area
3. `Game` calls `beat_tracker.evaluate_click(current_time)`
4. `BeatTracker` returns `ClickResult.PERFECT`
5. `Game` calls `chain_tracker.on_click_result(result)`
6. `Game` calculates notes earned and calls `currency_manager.add_notes(...)`
7. `Game` notifies `BeatIcon` and `FeedbackRenderer` of the result for visual feedback

## File Structure

```
src/beatclicker/
├── core/
│   ├── __init__.py
│   ├── beat_tracker.py
│   ├── chain_tracker.py
│   └── currency_manager.py
├── ui/
│   ├── __init__.py
│   ├── components.py
│   ├── beat_icon.py
│   ├── tempo_bar.py
│   └── ...
├── game.py
└── main.py
```

## Testing Strategy

Core layer can be tested without PyGame:

```python
def test_perfect_timing():
    tracker = BeatTracker(bpm=120)
    tracker.update(250)  # Advance to beat center (500ms beat, so 250ms = center)
    result = tracker.evaluate_click(250)
    assert result == ClickResult.PERFECT
```

UI components require PyGame but can be tested with a mock surface.
