# Species configuration (`species.ini`)

AntSim creature archetypes are defined in [species.ini](species.ini),
one INI section per species. The active species is selected by
`SPECIES` in `src/antsim/config.py` (a section name from this file);
the file location itself is `SPECIES_FILE` in the same place.

(`instruments.json` in this directory belongs to the dormant
BeatClicker layer and is unrelated.)

## Format

```ini
[myspecies]                  ; section name = species name (save-file tag)
senses = whiskers            ; each axis names a type...
senses.sector_count = 5      ; ...and dotted keys set its parameters
motors = direct_drive
motors.max_speed = 140
motors.turn_rate = 4.0
brain = mlp
brain.hidden = 8,4           ; comma list = multiple hidden layers
mutation = annealed          ; optional; omit for static defaults
mutation.window = 10
```

- `senses`, `motors`, and `brain` are required; `mutation`,
  `crossover`, and `fitness` are optional (defaults: `static`,
  `uniform`, and `food_total`, with standard tuning).
- Parameters are the constructors' keyword arguments, validated at
  load: unknown type names, misspelled parameters, and unparseable
  values all fail at startup with the section and key named.
- Parameters with defaults may be omitted.
- Comments: full-line with `#` or `;`, inline (after a value) with
  `#`. Convention: a leading `;` marks a disabled-but-documented key.

## The `[DEFAULT]` section

An optional `[DEFAULT]` section holds keys inherited by every species
— the shipped file uses it to state the standard mutation tuning
explicitly. Any axis can be defaulted the same way (shared motors,
a common vision range, and so on).

- A species' own keys override inherited ones, key by key.
- An inherited parameter that a species' chosen type doesn't accept
  is skipped for that species (e.g. a default `mutation.window` is
  annealed-only and ignored by a species using `static`). There is
  no way to *unset* an inherited key — override it or restructure
  the default.
- Safety net: a `[DEFAULT]` parameter that fits **no** type of its
  axis is treated as a typo and rejected at load. Keys written in a
  species' own section are always validated strictly against its
  chosen type.

**Genome compatibility:** anything that changes genome length —
senses type/shape, brain topology, switching a gene-carrying mutation
strategy (`self_adaptive`) on or off — starts that species' lineage
fresh. The old save file is ignored, never deleted; the fitness CSV
always survives.

## Senses

| type | parameters | notes |
|---|---|---|
| `food_compass` | `vision_range` | Bearing + distance to nearest food, energy, bias. 5 inputs. |
| `speed_aware_compass` | `vision_range`, `max_speed` | Compass plus own speed, normalized by `max_speed` — keep it equal to the motors' top speed. 6 inputs. |
| `whiskers` | `sector_count`, `fov_degrees`, `vision_range` | Food proximity per wedge across a forward arc, plus wall ahead, energy, bias. `sector_count + 3` inputs. |
| `entity_vision` | `vision_range`, `fov_degrees` (optional; omit for omnidirectional), `max_speed` (optional; adds a proprioceptive speed input) | Set family: one egocentric tuple per entity in range. Pair with `brain = set` or `set_rnn` only. |

## Motors

| type | parameters | notes |
|---|---|---|
| `direct_drive` | `max_speed`, `turn_rate` | Outputs set velocity directly. 2 outputs. |
| `momentum_drive` | `max_speed`, `accel`, `drag`, `turn_rate`, `speed_turn_penalty` | Thrust fights drag; braking is a learnable skill. 2 outputs. |

## Brains

| type | parameters | notes |
|---|---|---|
| `mlp` | `hidden` (comma list, e.g. `6` or `8,4`) | Feedforward tanh MLP. |
| `rnn` | `hidden` (single int) | Elman recurrent net; state resets each spawn. |
| `set` | `encoder_out`, `hidden` (comma list) | Set-pooling brain: shared per-entity encoder, sum pool, MLP core. Requires `entity_vision` senses. |
| `set_rnn` | `encoder_out`, `hidden` (single int) | As `set`, but the core is an Elman RNN — the pool is what it sees now, the recurrence is what it remembers. Requires `entity_vision` senses. |
| `conv` | `whiskers`, `kernel` (odd, <= whiskers), `filters`, `hidden` (comma list) | Whisker convolution: entities binned into a circular retina of `whiskers` direction cells, one shared kernel slid over them, MLP core reading the per-direction feature map. Requires `entity_vision` senses. |
| `conv_rnn` | `whiskers`, `kernel`, `filters`, `hidden` (single int) | As `conv`, with an Elman RNN core. Requires `entity_vision` senses. |
| `attn` | `queries`, `dim`, `hidden` (comma list) | Attention pooling: `queries` learned queries softmax-attend over key/value-mapped entities; a learned null token keeps pooling density-sensitive. MLP core. Requires `entity_vision` senses. |
| `attn_rnn` | `queries`, `dim`, `hidden` (single int) | As `attn`, with an Elman RNN core. Requires `entity_vision` senses. |

## Mutation strategies

All parameters are optional; defaults shown.

| type | parameters | notes |
|---|---|---|
| `static` | `rate` (0.04), `sigma` (0.1), `reset_rate` (0.005) | Fixed mutation size. |
| `annealed` | static's, plus `window` (15), `min_factor` (0.25), `burst_factor` (3.0) | Sigma shrinks after fitness records, bursts after `window` stalled generations. |
| `self_adaptive` | `rate` (0.04), `sigma` (0.1), `reset_rate` (0.005), `tau` (0.2), `floor` (0.02), `ceil` (1.0) | Each genome carries its own sigma gene (+1 gene: old saves start fresh). |

`rate` is the per-gene chance of gaussian perturbation, `sigma` its
standard deviation, `reset_rate` the per-gene chance of full
re-randomization. `sigma` means the same knob everywhere but operates
differently under `self_adaptive`: it seeds each fresh genome's sigma
gene rather than acting as a constant — selection tunes it from
there. Only one strategy is active per species — annealing and
self-adaptation both steer sigma and must not be combined.

## Crossover strategies

How two selected parents recombine into a child. All parameters are
optional; defaults shown. Crossover never changes genome length, so
switching strategies keeps existing saves valid.

| type | parameters | notes |
|---|---|---|
| `uniform` | — | Each gene from either parent with equal odds. The default. |
| `sbx` | `eta` (15.0) | Simulated Binary Crossover: per-gene *blending* around the parents' values. Higher `eta` keeps children closer to their parents. |
| `modular` | `whole_module_rate` (0.2), `genome_split_rate` (0.05) | One single-point split per brain module (a layer, an RNN's recurrent weights, a set brain's encoder), so co-adapted blocks travel intact. `whole_module_rate` is the per-module chance of copying it whole from one parent; `genome_split_rate` the chance of a single genome-wide split instead. |

## Fitness policies

How a creature's trial is scored for selection. Parent selection is
tournament (rank-based), so a policy changes *what* is selected for,
not how strongly. Switching policies keeps saves valid (genome length
is untouched) but re-defines what the fitness CSV's numbers mean —
the graph's history stops being comparable, exactly as a trial-length
change does.

| type | parameters | notes |
|---|---|---|
| `food_total` | `food_weight` (100.0) | The original formula: `food x weight + seconds alive`. Numbers scale with trial length. The default. |
| `food_rate` | `food_weight` (100.0) | Pellets per trial second — the same appetite, trial-length invariant. |
| `absorbed_rate` | — | Energy banked per trial second — `food_rate` with the full-tank discount: meals at the energy cap score nothing. Gradient exists from generation 0 (no dead zone) to the top (no ceiling). Favors high-turnover eaters. Trial-length invariant. |
| `mean_energy` | — | Average energy held across the trial (dead time counts as zero). Rewards staying fed continuously: frugal movement, timely eating; gorging at the cap adds nothing. Trial-length invariant. Note: weak gradient at both extremes — slow starts from scratch, and saturates once most of the roster stays fed. |
| `thrift` | — | `(seconds alive / trial length) x (energy absorbed / energy spent)`. Efficiency specialists. Sitting still absorbs nothing and scores zero; eating at a full tank doesn't count. Trial-length invariant. |
| `grouping` | `min_meals` (1.0), `food_weight` (0.5) | **Survival-gated**: fed survivors rank by `food^w x company^(1-w)`, where company is the time-averaged sum over peers of `R/(R+d)` (1.0 at contact, 0.5 at `NEIGHBOR_RADIUS`, fading with no cutoff). Approaching pays at every range; crowd size matters. |
| `spacing` | `min_meals` (1.0), `food_weight` (0.5) | **Survival-gated**, the exact complement: `food^w x dispersal^(1-w)`, dispersal being the mean of `d/(R+d)` across peers (0..1). Every retreat pays, near peers dominate the penalty, and the diminishing tail keeps corner-camping from beating sensible spread. |

The style bonus is a *product*, not a weighted sum — either factor
near zero collapses it, and improving your weaker factor always pays
most, so it breeds balance where a sum breeds specialists (pay the
meal quota, then huddle). Both factors are time-averaged rates
(pellets per second, mean company/dispersal), so bonus magnitudes
stay comparable across trial lengths. `food_weight` is a unitless
emphasis share: `0` is pure style, `1` pure food, `0.5` the geometric
mean. Only the exponent ratios affect selection — rescaling a factor
rescales every bonus identically — so a factor's raw *size* can't
dominate ranks; only its *spread* between creatures can, and the
exponent is the dial for that.

The survival gate is lexicographic, in four tiers (bottom to top):

1. **Freeloaders** — survived the trial but ate nothing — score a
   flat **0**, below every casualty. A short trial is survivable by
   idling on the starting energy alone; that's a slow death the
   clock was too short to show, not a strategy worth breeding.
2. **Casualties** score their survival time as a fraction of the
   trial, in (0, 1) — the only gradient until something survives
   honestly, and nothing dead reaches 1.
3. **Underfed survivors** (ate something, but under `min_meals`)
   score `1 + pellets eaten` — above every casualty, gradient
   pointing at food.
4. **Fed survivors** score `1 + min_meals + bonus`; only they
   compete on the style bonus.

Gated scores are small numbers (a fed survivor starts at
`1 + min_meals`), so the fitness graph's scale under these policies
is nothing like `food_total`'s thousands. `NEIGHBOR_RADIUS` (in
`src/antsim/config.py`) is not a boundary but the kernel's
half-weight distance — nothing special happens at it.
