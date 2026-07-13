# BeatClicker Design Notes

## Concept Overview

BeatClicker is a rhythm-based incremental game. Players accumulate currency through automatic beat generation and can amplify their earnings through precisely-timed clicks synchronized to the rhythm.

## Core Mechanics

### Currency

**Notes** - The primary currency, playing on the dual meaning of musical notes and currency notes.

### Beat Generation

- A base instrument (drum) strikes automatically at a fixed tempo (initially 60 BPM / once per second)
- Each beat generates a base amount of Notes
- Additional unlocked instruments layer onto the beat, increasing base production per beat

### Active Play: Timing Bonus

The timing system uses a hybrid approach:

- **On-beat clicks**: Clicking within the timing window applies a multiplier (2x-3x) to that beat's production
- **Off-beat clicks**: No bonus, but no penalty - preserves the "idle" nature
- **Idle play**: Base production continues without player input

This design rewards engagement without punishing inactivity.

### Progression

Potential unlock paths:

- New instruments (drums → bass → guitar → synth → etc.)
- Instrument quality upgrades (better production multipliers)
- Tempo tiers (unlockable, then togglable - faster = more opportunities but tighter timing)
- Harmony bonuses (instrument combinations that multiply each other)
- Song structures (verse/chorus phases with different multiplier opportunities)

## Technical Architecture

### Platform

- Python 3.x with PyGame
- 2D interface

### Audio Approach

**Current Implementation:**
FluidSynth with soundfonts (FluidR3_GM) via `pyfluidsynth`. This provides:

- Real-time MIDI synthesis
- General MIDI instrument library
- Programmatic control over pitch, velocity, duration
- Foundation for harmonic music generation

**Future Enhancement: Beat-Instrument Binding**

Currently all owned instruments play on every beat. A future refactor should:

- Bind each beat to a specific list of instruments
- Allow different instruments to play on different beats (e.g., drums on 1 and 3, bass on 2 and 4)
- Use instrument quantity to adjust volume or introduce slight timing offsets
- Timing offsets would create an "ensemble" effect (multiple violins slightly offset sound richer)
- This enables more musical arrangements as players acquire more instruments

### Core Components

1. **Beat Tracker**: Central timing backbone - manages tempo, beat events, and timing windows
2. **Input Handler**: Detects clicks and evaluates timing accuracy against current beat
3. **Currency Manager**: Tracks Notes, calculates production per beat, applies multipliers
4. **Instrument Manager**: Handles unlocked instruments and their contributions
5. **Renderer**: PyGame-based 2D visualization of rhythm, instruments, and UI

### Timing Window Design

The timing window determines how forgiving the click detection is:

- **Perfect**: ±50ms from beat center (3x multiplier)
- **Good**: ±100ms from beat center (2x multiplier)
- **Miss**: Outside window (1x / no bonus)

These values are initial estimates and will require playtesting to tune.

## Visual Feedback

Successful beats should provide satisfying feedback:

- **Flash/pulse** on the beat icon
- **Particle effects** radiating from the click
- **Glow** effect around the beat area
- **Text callouts**: "Nice!" for good timing, "Perfect!" for perfect timing

## Click Behavior

Clicks are evaluated relative to the timing window:

- **Early click (before window)**: Blocks further clicks for that beat. Breaks chain.
- **Click in window**: Applies timing multiplier. Maintains/builds chain.
- **Late click (after window)**: No effect on that beat. Does not break chain.

This creates a skill element: clicking too early is punished, but late clicks are safe (you just miss the bonus).

### Chain Bonus

Consecutive successful beats build a chain multiplier. The chain is broken by:

- Early (premature) clicks
- Not clicking during the window at all (purely idle play doesn't build chains, but doesn't break them either - TBD)

## Open Questions

- What's the right exponential curve for instrument costs and production values? (Empirical - requires playtesting)
- Does idle play break chains, or just fail to build them?
- Chain multiplier formula: additive (+0.1x per beat?) or multiplicative?
