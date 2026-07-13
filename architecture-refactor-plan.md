# BeatClicker Game Engine Architecture

## Overview

BeatClicker is built on a custom game engine that separates concerns into distinct
layers: Engine, Systems, GameMode, GameElements, and a parallel Widget hierarchy.
The Engine is fully agnostic — it could run any game depending on what Systems and
GameMode are registered. All game-specific code lives in `core/` and `ui/`.

**Diagram**: See `architecture-diagram.mmd` for a visual overview (Mermaid format).

---

## Layer Definitions

### 1. Scaffold

The Scaffold is a temporary bootstrapping object that wires a specific game into the
engine. It is created in `main.py`, calls `build(engine)`, and is then discarded.
The engine never knows it exists.

```python
class Scaffold(ABC):
    def build(self, engine: "Engine") -> None:  # Sealed. Calls hooks in order.
        self._initialize_systems(engine)
        self._initialize_game(engine)
        self._configure_game(engine)

    def _initialize_systems(self, engine: "Engine") -> None: ...  # Register systems
    def _initialize_game(self, engine: "Engine") -> None: ...     # Create and set starting mode
    def _configure_game(self, engine: "Engine") -> None: ...      # Post-system configuration
```

`build()` is sealed and calls hooks in a guaranteed order. Systems must exist before
the game mode is created, so `_initialize_systems` always runs first. Subclasses
override only the hooks they need. No `super()` calls required.

**BCScaffold** (`core/bc_scaffold.py`) is the BeatClicker concrete implementation.
It registers BCAudioSystem and WindowSystem, creates and sets the initial BCGameMode,
and loads save data.

**Scaffold does NOT**:
- Persist after `build()` completes
- Know what a click "means" (that's PlayerController)
- Own game state after setup (that belongs to GameMode and its elements)
- Get called by the engine (the engine never sees it)

---

### 2. Engine

The Engine is reusable infrastructure that runs any game:
- Maintains a Systems registry (infrastructure), keyed by ID
- Owns the active GameMode, which drives all game-element logic
- Owns the Chrono timing system for delta time measurement
- Runs the main loop: `handle_events() → active_mode.update(dt) → system render hooks`
- Calls lifecycle hooks on systems
- Fully agnostic — makes no assumptions about what systems or mode are registered
- All timing uses **float seconds** (dt parameter in update() is always seconds)

```python
class Engine:
    _systems: dict[int, System]             # Registry keyed by system_id
    _active_mode: GameMode | None           # Currently active game mode
    chrono: Chrono                          # Timing system (created in __init__)
    event_dispatcher: EventDispatcher       # Pub/sub system (created in __init__)

    def register_system(self, system: System) -> None
    def set_mode(self, mode: GameMode) -> None   # Exits current mode, enters new one
    def set_up(self) -> None               # Initialize all registered systems
    def get_system_by_id(self, system_id: int) -> System
    def get_system_by_name(self, name: str) -> System
    def get_systems_by_type(self, system_type: type) -> list[System]
    def run(self) -> None                  # Calls set_up(), then runs main loop
    def tear_down(self) -> None            # Exit active mode, tear down systems
```

`Chrono` and `EventDispatcher` are created by Engine in `__init__` and exposed as
named attributes. All other systems are registered by Scaffold.

Any game should only ever have one Engine. The single engine should be module-accessible,
instantiated the first time the module is loaded.

---

### 3. GameMode

GameMode defines a distinct phase of the game (gameplay, main menu, pause screen, etc.).
The Engine owns the active GameMode. When a mode is activated, it sets up its elements.
When deactivated, it tears them down.

```python
class GameMode(ABC):
    _elements: list[GameElement]           # Top-level elements owned by this mode

    def enter(self) -> None:               # Sealed. Calls _on_enter(), then sets up elements
    def exit(self) -> None:                # Sealed. Calls _on_exit(), tears down elements
    def update(self, dt: float) -> None:   # Traverses element tree, respects active/updatable
    def handle_event(self, event) -> bool: # Distributes events to elements in reverse order

    def _on_enter(self) -> None: ...       # Override to create and register elements
    def _on_exit(self) -> None: ...        # Override for cleanup before teardown
```

`enter()` and `exit()` are sealed. Subclasses never call `super()`.

GameMode owns its elements — managers, controllers, and widget contexts all live here.
The engine never touches elements directly. Switching modes tears down the old mode's
elements and sets up the new mode's elements automatically.

GameMode has no rendering responsibility. Painting is handled entirely by the Systems
layer — specifically WindowSystem's paint list, which WidgetContexts populate
autonomously via the EventDispatcher.

---

### 4. Systems

Systems are infrastructure — reusable building blocks that could work in any game.
They register with the Engine and implement lifecycle hooks as needed.

```python
class System(ABC):
    _system_id: int             # Unique system identifier, set on creation
    system_name: str            # Name for a system, not unique, editable

    def set_up(self) -> None:              # Sealed. Calls _on_set_up().
    def _on_set_up(self) -> None: ...      # Override to acquire resources
    def update(self, dt: float) -> None:   # dt in seconds (override directly)
    def render(self) -> None:              # Called each frame (override directly)
    def handle_event(self, event) -> bool: # Return True if consumed (override directly)
    def tear_down(self) -> None:           # Sealed. Calls _on_tear_down().
    def _on_tear_down(self) -> None: ...   # Override to release resources
```

**Lifecycle separation**: `__init__` stores configuration (no side effects, no external
resources). `_on_set_up` acquires resources and connects to hardware. This allows all
systems to be constructed before any are initialized.

**Engine calls all hooks unconditionally** on all systems every frame. No subscription
mechanism — unused hooks are no-ops.

| System | Location | Responsibility |
|--------|----------|----------------|
| **Chrono** | `engine/systems/` | Timing system (delta time, frame limiting) |
| **EventDispatcher** | `engine/systems/` | Pub/sub event channels for decoupled communication |
| **WindowSystem** | `engine/systems/` | PyGame window, z-sorted paint list, display flip |
| **AudioSystem** | `engine/systems/` | FluidSynth wrapper, note playback, soundfonts |

#### WindowSystem

WindowSystem owns the PyGame display surface and a z-sorted list of registered
WidgetContexts. On `_on_set_up()`, it subscribes to `paint_register`,
`paint_unregister`, and `paint_reorder` events via the EventDispatcher.

Each frame, `render()` calls `paint_context(surface)` on each registered context in
z-order, then flips the display. WindowSystem has no direct coupling to GameMode or
the element tree.

```python
class WindowSystem(System):
    @property
    def surface(self) -> pygame.Surface: ...    # Display surface (available after set_up)

    def render(self) -> None:
        # Iterate z-sorted paint list, call paint_context() on each, flip display
```

---

### 5. GameElements

GameElements are the entities that live inside a GameMode — managers, controllers,
widget contexts, and any other game objects with lifecycle and behavior. They form
a tree: each element can own child elements. Lifecycle cascades down the tree.

```python
class GameElement(ABC):
    _element_id: int               # Unique identifier, set on creation
    element_name: str              # Name, not unique, editable
    active: bool                   # When False, skips update for entire subtree
    updatable: bool                # Whether this element participates in update traversal
    _children: list[GameElement]   # Child elements owned by this element
    _components: list[Component]   # Components owned by this element

    def add_child(self, element: GameElement) -> None
    def add_component(self, component: Component) -> None

    def set_up(self) -> None:               # Sealed. Sets up components and children, calls _on_set_up()
    def _on_set_up(self) -> None: ...       # Override in subclasses

    def update(self, dt: float) -> None:    # If not active or not updatable, returns early.
    def _on_update(self, dt: float) -> None: ...

    def handle_event(self, event) -> bool:
    def _on_handle_event(self, event) -> bool: ...

    def tear_down(self) -> None:            # Sealed. Calls _on_tear_down(), tears down children and components.
    def _on_tear_down(self) -> None: ...
```

**Template Method pattern**: `set_up()` and `tear_down()` are sealed on the base class.
All lifecycle hooks are prefixed with `_on_` and are safe to override without `super()`.

**Tree traversal**: `update()` traverses the child tree with early-exit pruning. If
`active` is False, the entire subtree is skipped.

**Parent-child communication**: A parent directly accesses and updates its children
since it owns them. Cross-element communication goes through the EventDispatcher.

**GameElements have no painting responsibility.** Anything visual is a WidgetContext,
which self-registers with WindowSystem independently of the element tree traversal.

**Subtypes**:

| Subtype | Default Flags | Responsibility |
|---------|---------------|----------------|
| **Manager** | updatable=True | Domain logic (Store, MusicController, ChainTracker) |
| **Controller** | updatable=True | User or AI input binding (PlayerController) |
| **WidgetContext** | updatable=True | Owns and paints a Widget subtree; registers with WindowSystem |

---

### 6. State (Pure Data)

State classes hold data. They may have helper functions but minimal logic.

| State | Persistence | Contents |
|-------|-------------|----------|
| **PlayerState** | Saved to disk | notes, inventory (Dict[str, int]), calibration_offset |
| **SessionState** | Runtime only | chain_tracker (resets each launch) |

### 7. Static Data

**Catalog**: Dict[str, Instrument] loaded once at startup from `config/instruments.json`.
Immutable reference data for instrument definitions (costs, MIDI config, etc.).

---

## Widget Hierarchy

Widgets are **not** GameElement subtypes. They exist in a parallel hierarchy, owned
and managed by WidgetContexts. The GameElement tree handles lifecycle and update;
the Widget tree handles painting and interaction.

### Widget Base Class

```python
class Widget(ABC):
    z_index: int            # Position within owning Container's z-order
    visible: bool           # Whether this widget is drawn
    enabled: bool           # Whether this widget is interactive
    _widget_context: WidgetContext  # Direct reference to owning WidgetContext

    def update(self, dt: float) -> None: ...
    def draw(self, surface: Surface) -> None: ...   # Abstract: visual output
    def handle_event(self, event) -> bool: ...
    def fire_event(self, event_name: str, **params) -> None:
        # Calls _widget_context.receive_event(self, event_name, **params)
```

`_widget_context` is set by Container when a widget is added to the tree.

### Widget Class Hierarchy

```
Widget (ABC)
├── Container (concrete)         # Owns children, propagates _widget_context
│   └── Panel                    # (engine/widgets/widgets.py)
│       ├── StorePanel           # (ui/)
│       ├── MenuTab              # (ui/)
│       └── CalibrationPanel     # (ui/)
├── ReadOnlyView (ABC)           # Display-only, no-op handle_event
│   └── Label                    # (engine/widgets/widgets.py)
│       ├── CurrencyDisplay      # (ui/)
│       └── ChainDisplay         # (ui/)
└── Button                       # Concrete clickable widget (engine/widgets/widgets.py)
```

### Container Behavior
- Maintains `_children: list[Widget]` sorted by z_index
- `add_child(child)`: Adds child, propagates `_widget_context` reference down to child
- `draw(surface)`: Draws self, then draws children in z-order (bottom-first)
- `handle_event(event)`: Routes to children in reverse z-order (top-first), stops on first consumer
- `update(dt)`: Cascades to all children

### WidgetContext (GameElement subtype)

WidgetContext bridges the two hierarchies. It is a GameElement that owns a root Widget,
manages UI event dispatch, and self-registers with WindowSystem via paint events.

```python
class WidgetContext(GameElement):
    visible: bool                              # Whether the entire context is painted
    z_index: int                               # Global paint order in WindowSystem
    _root: Widget                              # Root widget (typically a Container)
    _handlers: dict[tuple[Widget, str], Callable]  # (widget, event_name) → handler

    def register_handler(self, widget: Widget, event_name: str, handler: Callable) -> None
    def receive_event(self, widget: Widget, event_name: str, **params) -> None
    def paint_context(self, surface: Surface) -> None  # Called by WindowSystem each frame

    def _on_set_up(self) -> None:    # Publishes paint_register
    def _on_tear_down(self) -> None: # Publishes paint_unregister
    def _on_update(self, dt) -> None:         # Delegates to _root.update(dt)
    def _on_handle_event(self, event) -> bool: # Delegates to _root.handle_event(event)
```

`paint_context(surface)` is the public contract between WindowSystem and WidgetContext.
WindowSystem calls it directly — it is not part of the GameElement lifecycle traversal.
`visible` is checked inside `paint_context()`; a non-visible context is a no-op.

### UI Event Flow

Widget fires `fire_event(event_name, **params)` → WidgetContext receives it via
`receive_event(widget, event_name, **params)` → dispatch table lookup → handler called.

This is point-to-point, not broadcast. UI events do **not** go through EventDispatcher.

### Multiple WidgetContexts per GameMode

Each major UI area has its own concrete WidgetContext subclass registered with BCGameMode:

| WidgetContext | Owns |
|---|---|
| `GameHUDContext` | CurrencyDisplay, BeatIcon, ChainDisplay, TempoBar |
| `StoreContext` | StorePanel |
| `MenuContext` | MenuTab, CalibrationPanel |

### Z-Index Assignments

```python
Z_BACKGROUND = 0      # Background elements
Z_CONTENT = 10        # Main content (TempoBar, BeatIcon)
Z_OVERLAY = 20        # Currency, Chain displays
Z_PANEL = 30          # StorePanel, CalibrationPanel
Z_MENU = 40           # MenuTab button
Z_DROPDOWN = 50       # MenuTab dropdown (when open)
Z_MODAL = 100         # Future: modal dialogs
```

---

## Lifecycle Flow

```
main.py
    │
    ├── scaffold = BCScaffold()
    └── scaffold.build(engine)
            │
            ├── _initialize_systems(engine)
            │       ├── engine.register_system(BCAudioSystem(...))
            │       └── engine.register_system(WindowSystem(...))
            │
            ├── _initialize_game(engine)
            │       └── engine.set_mode(BCGameMode(...))
            │
            └── _configure_game(engine)
                    └── (load save data, read config, etc.)

engine.run()
    │
    ├── Engine.set_up()
    │       └── For each registered system (in registration order):
    │               ├── BCAudioSystem._on_set_up() → Initialize FluidSynth
    │               └── WindowSystem._on_set_up() → Initialize display, subscribe to paint events
    │
    ├── active_mode.enter()
    │       └── BCGameMode._on_enter():
    │               ├── Create managers (MusicController, Store, ChainTracker)
    │               ├── Create controllers (PlayerController)
    │               └── Create and set up widget contexts (GameHUDContext, StoreContext, MenuContext)
    │                       └── Each context publishes paint_register → WindowSystem adds to paint list
    │
    ▼
    [MAIN LOOP]
    │
    ├── dt = chrono.tick(60) → Returns float seconds
    │
    ├── _handle_events()
    │       ├── For each system: system.handle_event(event)
    │       │       └── WindowSystem handles ESC → posts QUIT
    │       └── active_mode.handle_event(event)
    │               └── Distributes to elements in reverse order (last registered = highest priority)
    │
    ├── active_mode.update(dt)
    │       └── Traverses element tree (active=True, updatable=True elements only):
    │               ├── MusicController._on_update(dt) → Advances timing, manages patterns
    │               ├── ChainTracker._on_update(dt) → Updates combo state
    │               └── WidgetContext._on_update(dt) → Delegates to root widget
    │
    └── system render hooks
            ├── Chrono: no-op
            ├── EventDispatcher: no-op
            ├── BCAudioSystem: no-op
            └── WindowSystem.render():
                    ├── For each WidgetContext in z-order: ctx.paint_context(surface)
                    │       └── If visible: _root.draw(surface) → cascades through widget tree
                    └── pygame.display.flip()
```

---

## Components

Components are reusable pieces of functionality that attach to GameElements.
They follow composition over inheritance — an element "has a" Broadcaster,
not "is a" Broadcaster.

```python
class Component:
    def set_up(self) -> None: pass
    def tear_down(self) -> None: pass
```

`GameElement.add_component()` calls `set_up()` immediately. `GameElement.tear_down()`
tears down all components automatically after children are torn down.

| Component | Location | Purpose |
|-----------|----------|---------|
| **Broadcaster** | `engine/components/` | Publishes events to channels |
| **Listener** | `engine/components/` | Subscribes to channels, tracks subscriptions for auto-cleanup |

---

## Event System

### EventDispatcher

```python
class EventDispatcher(System):
    def subscribe(self, channel: str, callback: Callable) -> int
    def unsubscribe(self, channel: str, subscription_id: int) -> None
    def publish(self, channel: str, **kwargs) -> None
```

- `subscribe()` returns a subscription ID; creates channel if needed
- `publish()` logs a warning if a channel has no subscribers (catches typos at the call site)

### Broadcaster Component

Simple wrapper. Objects publish without knowing EventDispatcher exists.

### Listener Component

Tracks subscription IDs internally. `tear_down()` unsubscribes all automatically.

### Event Channels

| Channel | Data | Publisher | Subscribers |
|---------|------|-----------|-------------|
| `beat_hit` | `timing, accuracy` | MusicController | ChainTracker, UI |
| `chain_changed` | `chain, multiplier` | ChainTracker | ChainDisplay |
| `notes_changed` | `notes` | PlayerState | CurrencyDisplay |
| `inventory_changed` | `inventory` | Store | StorePanel |
| `paint_register` | `widget_context, z_index` | WidgetContext (on set_up) | WindowSystem |
| `paint_unregister` | `widget_context` | WidgetContext (on tear_down) | WindowSystem |
| `paint_reorder` | `widget_context, z_index` | WidgetContext (on z-index change) | WindowSystem |

### Service Access

Game elements look up systems via engine getter functions in `_on_set_up()`:

```python
class MusicController(Manager):
    def _on_set_up(self) -> None:
        self.audio = engine.get_system_by_name("BCAudioSystem")
        self.broadcaster = Broadcaster(engine.event_dispatcher)
        self.add_component(self.broadcaster)
```

---

## File Organization

```
src/beatclicker/
├── main.py                           # Entry point: scaffold.build(engine); engine.run()
│
├── engine/                           # REUSABLE ENGINE INFRASTRUCTURE
│   ├── __init__.py
│   ├── engine.py                     # Engine class - systems registry + active mode, runs loop
│   ├── system.py                     # System ABC - infrastructure lifecycle
│   ├── game_element.py               # GameElement ABC - tree node, lifecycle, capability flags
│   ├── game_mode.py                  # GameMode ABC - owns elements, drives update/event cycle
│   ├── scaffold.py                   # Scaffold ABC - bootstrapping contract
│   ├── component.py                  # Component ABC - composable functionality
│   ├── components/
│   │   ├── broadcaster.py            # Publishes events
│   │   └── listener.py               # Subscribes to events
│   └── systems/
│       ├── chrono.py                 # Timing system
│       ├── event_dispatcher.py       # Pub/sub event system
│       ├── window_system.py          # PyGame window, z-sorted paint list, display flip
│       └── audio_system.py           # FluidSynth wrapper
│   └── widgets/
│       ├── widget.py                 # Widget ABC
│       ├── container.py              # Widget subtype - owns children
│       ├── readonly_view.py          # Widget subtype - display only
│       ├── widget_context.py         # WidgetContext - GameElement that owns a Widget subtree
│       └── widgets.py                # Concrete widgets: Label, Panel, Button
│
├── core/                             # GAME-SPECIFIC: SCAFFOLD + MODE + ELEMENTS + STATE + DATA
│   ├── config.py                     # Path constants
│   ├── bc_scaffold.py                # Scaffold: registers systems, sets starting mode
│   ├── bc_audio_system.py            # AudioSystem: loads soundfont + catalog instruments
│   ├── bc_game_mode.py               # GameMode: owns all BeatClicker game elements
│   ├── game_hud_context.py           # WidgetContext: CurrencyDisplay, BeatIcon, ChainDisplay, TempoBar
│   ├── store_context.py              # WidgetContext: StorePanel
│   ├── menu_context.py               # WidgetContext: MenuTab, CalibrationPanel
│   ├── music_controller.py           # Manager: beat/pattern coordination
│   ├── store.py                      # Manager: pricing, transactions
│   ├── chain_tracker.py              # Manager: chain/combo logic
│   ├── player_controller.py          # Controller: handles user input
│   ├── beat_tracker.py               # Beat timing logic (internal to MusicController)
│   ├── pattern_manager.py            # Pattern generation (internal to MusicController)
│   ├── player_state.py               # Data: notes, inventory, calibration
│   ├── session_state.py              # Data: runtime state
│   ├── catalog.py                    # load_catalog() → Dict[str, Instrument]
│   ├── instrument.py                 # Instrument data class
│   ├── beat.py                       # Beat data class
│   ├── save_manager.py               # Save/load player state to disk
│   ├── measure_tracker.py            # Measure/phrase tracking
│   └── music_theory.py               # Scale, chord helpers
│
└── ui/                               # GAME-SPECIFIC WIDGETS (View layer)
    ├── beat_icon.py
    ├── tempo_bar.py
    ├── store_panel.py
    ├── menu_tab.py
    ├── calibration_panel.py
    ├── currency_display.py
    └── chain_display.py
```

---

## Key Design Decisions

### Why Engine + Systems instead of a monolithic Game class?

The original `game.py` did everything: owned the window, ran the loop, managed UI,
handled input, tracked state — 500+ lines that were hard to test, modify, or reuse.

The Engine pattern separates concerns:
- **Engine**: Reusable loop runner and system container
- **Systems**: Self-contained units of infrastructure
- **Scaffold**: Temporary bootstrapping; discarded after `build()`

### Why GameMode?

Without GameMode, the engine directly owns game elements — but game elements are
scene-dependent. A main menu and a gameplay session need entirely different elements.
GameMode provides a clean boundary: switching modes tears down one set of elements
and sets up another, with no special casing anywhere.

### Why does GameMode have no painting responsibility?

Painting is decoupled from the element tree entirely. WidgetContexts self-register
with WindowSystem via the EventDispatcher on `set_up` and self-unregister on
`tear_down`. WindowSystem maintains a z-sorted paint list and calls
`paint_context(surface)` on each registered context every frame.

GameMode and Engine never touch the surface. This decoupling means:
- GameMode can be switched without WindowSystem knowing
- Z-ordering is globally correct regardless of element registration order
- Future rendering systems (sprites, particles) follow the same registration pattern

### Why WidgetContext, not Widget-as-GameElement?

Widgets and GameElements represent two hierarchies with different concerns. GameElements
form a lifecycle tree: set_up, update, tear_down cascade top-down. Widgets form a visual
tree: draw calls cascade through Containers, z-ordering is local, and event routing is
input-driven.

WidgetContext bridges them cleanly. It is a GameElement (lifecycle, update) that owns
a Widget subtree (visual, draw). Each WidgetContext is a stacking context: WindowSystem
manages their global z-order; each context manages its own internal z-order through
Container.

### Why Scaffold?

Scaffold formalizes the bootstrapping step. It's temporary — created in `main.py`,
used once, and discarded. The sealed `build()` with ordered hooks guarantees systems
exist before the game mode tries to use them.

---

## Future Improvements

See `suggestions.md` for a tracked list of known improvements.
