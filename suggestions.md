# Engine Suggestions

Known improvements identified during architecture review. None are blockers.

---

## 1. Rename `Widget.draw()` → `Widget.paint()` ✅

---

## 2. Inconsistent EventDispatcher access

`WidgetContext._on_set_up()` and `WindowSystem._on_set_up()` both call
`engine.get_system_by_name("EventDispatcher")` via string lookup. `engine.event_dispatcher`
already exists as a typed named attribute — guaranteed present because Engine creates it
in `__init__`. The string lookup is susceptible to typos and bypasses type checking.

**Fix**: Use `engine.event_dispatcher` directly in both places.

---

## 3. `engine.py` imports pygame directly

`engine.py` imports `pygame` at the top level and calls `pygame.event.get()` in
`_handle_events()`. This couples the engine to pygame's event loop and contradicts
the documented "fully agnostic" design intent.

**Fix**: Move event polling into `WindowSystem`. WindowSystem already handles window-level
events and owns the display; it should also own the pygame event queue. Engine would
call a `poll_events()` hook on systems, or receive events via a callback registered
during `set_up()`.

This is a larger refactor.

---

## 4. Chrono timing precision

`Chrono.tick()` uses `pygame.Clock.tick()`, which returns integer milliseconds. For a
rhythm game, this loses sub-millisecond precision at the timing authority level.

**Fix**: Replace with `time.perf_counter()` for delta time measurement. Already noted
as a TODO in `chrono.py`.

---

## 5. WidgetContext as a Component

Currently WidgetContext is a GameElement subtype. Architecturally it could be a
Component attached to a GameElement instead — a Store Manager could carry a StorePanel
component rather than being a sibling to StoreContext in the element tree. This would
unify an element with its visual representation.

Requires expanding the Component interface to support `update()` and `handle_event()`
delegation, since Components currently only have `set_up()` and `tear_down()`.

**Not planned for now.**

---

## 6. MenuTab modal conversion

MenuTab's "dropdown" is not a true modal. It is an overlay drawn conditionally when
`menu_open` is True, rather than a proper child widget with its own lifecycle.

**Future work**: Convert to a Modal widget extending Container, rendered at Z_MODAL
(z_index=100), with backdrop-click dismissal. MenuTab would create/destroy or show/hide
the modal instead of toggling a flag.
