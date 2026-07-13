# Melodic Pattern System

## Overview

The melodic pattern system creates musical variation in BeatClicker by organizing notes into a hierarchical structure: **beats → measures → phrases**. Instead of playing the same note on every beat, instruments follow chord progressions and resolve at phrase endings, creating a sense of musical direction and satisfaction.

## Architecture

```
Beat resolves
    ↓
Game._on_beat_resolve(beat)
    ↓
PatternManager.get_notes_for_beat(beat_id, owned_instruments)
    ├── PhraseTracker → position in phrase (beat, measure, phrase)
    ├── ChordProgression → current chord for this measure
    ├── DrumPattern → List[DrumHit] based on beat position
    └── Melody generation → chord tones + resolution logic
    ↓
BeatNotes(drum_hits, melodic_notes)
    ↓
AudioManager.play_voice() for each note
```

## Core Concepts

### Musical Hierarchy

```
Phrase (4 measures by default)
├── Measure 1: Chord I (tonic)
│   ├── Beat 1 (strong) → chord tone
│   ├── Beat 2 (weak)   → any scale degree
│   ├── Beat 3 (strong) → chord tone
│   └── Beat 4 (weak)   → any scale degree
├── Measure 2: Chord IV (subdominant)
│   └── ...
├── Measure 3: Chord V (dominant) ← creates tension
│   └── ...
└── Measure 4: Chord I (tonic) ← resolution
    └── Beat 4: FORCED to tonic (degree 1)
```

### Chord Progressions

A chord progression defines which chord plays during each measure of a phrase. The default is **I-IV-V-I**:

| Measure | Chord | Scale Degree | Function |
|---------|-------|--------------|----------|
| 1 | I | 1 (C) | Tonic - home base |
| 2 | IV | 4 (F) | Subdominant - movement |
| 3 | V | 5 (G) | Dominant - tension |
| 4 | I | 1 (C) | Tonic - resolution |

The V chord (dominant) naturally "wants" to resolve to I (tonic), creating the tension-release cycle that makes music feel satisfying.

### Pre-defined Progressions

| Name | Chords | Character |
|------|--------|-----------|
| `PROGRESSION_I_IV_V_I` | I-IV-V-I | Classic, resolving |
| `PROGRESSION_I_V_VI_IV` | I-V-vi-IV | Pop/rock standard |
| `PROGRESSION_I_VI_IV_V` | I-vi-IV-V | 50s progression |
| `PROGRESSION_I_IV_I_V` | I-IV-I-V | Simple alternating |

### Chord Tones vs Scale Degrees

- **Chord tones**: The root, third, and fifth of the current chord. Always consonant.
- **Scale degrees**: Any note in the scale (1-7). May or may not be consonant with current chord.

On **strong beats** (1 and 3 in 4/4 time), the melody prefers chord tones for harmonic clarity.
On **weak beats** (2 and 4), the melody has more freedom but still biases toward chord tones (60/40 split).

### Forced Resolution

On the **last beat of a phrase**, the melody is forced to play degree 1 (the tonic). This creates a clear sense of arrival and completion, regardless of what came before.

## Module Structure

### `music_theory.py`

Provides musical scale generation.

```python
class ScaleType(Enum):
    MAJOR, MINOR, PENTATONIC_MAJOR, PENTATONIC_MINOR

class Scale:
    def __init__(self, root: int, scale_type: ScaleType)
    def get_notes_in_range(low, high) -> List[int]
    def get_degree(degree, octave_offset=0) -> int
    def is_in_scale(note) -> bool
```

**Key insight**: Scale degrees are 1-indexed and wrap to higher octaves. Degree 8 = degree 1 + one octave.

### `measure_tracker.py`

Tracks hierarchical position within musical structure.

```python
class TimeSignature(NamedTuple):
    beats_per_measure: int
    beat_value: int

class MeasureTracker:
    def get_beat_in_measure(beat_id) -> int  # 1-4 for 4/4
    def get_measure_number(beat_id) -> int
    def is_downbeat(beat_id) -> bool
    def is_strong_beat(beat_id) -> bool

class PhraseTracker:
    def get_measure_in_phrase(beat_id) -> int  # 1-4 for 4-measure phrase
    def get_phrase_number(beat_id) -> int
    def is_phrase_start(beat_id) -> bool
    def is_phrase_end(beat_id) -> bool  # Resolution point
```

### `pattern_manager.py`

Orchestrates note generation with musical awareness.

```python
class ChordProgression:
    def __init__(self, chords: List[int])  # List of scale degrees
    def get_chord_root(measure_in_phrase) -> int
    def get_chord_tones(measure_in_phrase) -> List[int]  # [root, 3rd, 5th]

class DrumPattern:
    def get_hits(beat_in_measure) -> List[DrumHit]

class PatternManager:
    def __init__(self, scale, time_signature, phrase_length,
                 chord_progression, drum_pattern, ...)
    def get_notes_for_beat(beat_id, owned_instruments) -> BeatNotes
```

## Melody Generation Algorithm

```python
def _get_melody_degree(beat_id):
    # 1. Force resolution at phrase end
    if is_phrase_end(beat_id):
        return 1  # Tonic

    # 2. Get current chord context
    measure = get_measure_in_phrase(beat_id)
    chord_tones = chord_progression.get_chord_tones(measure)

    # 3. Strong beats prefer chord tones
    if is_strong_beat(beat_id):
        return random.choice(chord_tones)

    # 4. Weak beats: 60% chord tone, 40% any scale degree
    if random.random() < 0.6:
        return random.choice(chord_tones)
    else:
        return random.randint(1, 7)
```

## Harmony Generation

When multiple melodic instruments are owned:
- **Lead instrument** (default: trumpet) plays the melody
- **Harmony instruments** (e.g., violin) play chord tones (3rd or 5th)

This ensures all instruments playing simultaneously are consonant.

```python
def _get_harmony_note(beat_id, harmony_index):
    chord_tones = get_current_chord_tones(beat_id)

    # Force resolution on phrase end
    if is_phrase_end(beat_id):
        chord_tones = get_tonic_chord_tones()

    # harmony_index 0 = third, 1 = fifth
    return chord_tones[1 + harmony_index]
```

## Drum Patterns

Drums follow beat-position patterns independent of harmony.

| Pattern | Beat 1 | Beat 2 | Beat 3 | Beat 4 |
|---------|--------|--------|--------|--------|
| ORCHESTRAL (default) | Bass | - | - | - |
| MARCH | Bass | - | Bass | - |
| BASIC_ROCK | Bass | Snare+HH | Bass | Snare+HH |
| KICK_ONLY | Bass | Bass | Bass | Bass |

The orchestral pattern is default because the current instruments (trumpet, violin) are orchestral.

## Configuration Defaults

| Setting | Default | Rationale |
|---------|---------|-----------|
| Scale | C Major (root=60) | Simple, no accidentals |
| Time Signature | 4/4 | Standard |
| Phrase Length | 4 measures | Common phrase length |
| Chord Progression | I-IV-V-I | Classic resolution |
| Drum Pattern | ORCHESTRAL | Matches trumpet/violin |
| Melodic Mode | RANDOM | Musical but unpredictable |
| Melodic Range | 60-72 | One octave from middle C |
| Lead Instrument | TRUMPET | First melodic instrument unlocked |

## Pattern Modes

| Mode | Behavior |
|------|----------|
| RANDOM | Random chord/scale tones per beat (default) |
| SEQUENTIAL | Step through chord tones in order |
| MEASURE | Follow pre-defined melodic pattern, offset by chord root |

## Future Considerations

### Different Musical Styles
The system is designed to support different "styles" that could be unlocked:
- Rock style: BASIC_ROCK drums, faster tempo
- Jazz style: Extended chords, swing rhythm
- Classical style: Orchestral, slower, more structured patterns

### Beat Subdivisions
Currently all notes play on the beat. Future work could add:
- Grace notes (quick notes before the beat)
- Syncopation (notes between beats)
- Different note durations per instrument

### Longer Form Structure
Phrases could be grouped into sections (verse, chorus) with different progressions or keys, creating complete "songs" that evolve over time.

## File Locations

- `src/beatclicker/core/music_theory.py` - Scale, ScaleType
- `src/beatclicker/core/measure_tracker.py` - TimeSignature, MeasureTracker, PhraseTracker
- `src/beatclicker/core/pattern_manager.py` - ChordProgression, DrumPattern, MelodicPattern, PatternManager
- `src/beatclicker/game.py` - Integration point (PatternManager instantiation, _play_beat_sounds)
