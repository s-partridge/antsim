# AntSim

A genetic-algorithm creature simulator built on the BeatClicker engine.
Creatures with small neural-network brains evolve to find food; the
music-specific `beatclicker/core` layer is intentionally unused.

## Running

```bash
poetry run antsim              # or: poetry run python -m antsim.main
poetry run pytest              # test suite
```

## Controls and input routing

| Input | Handler | Effect |
|---|---|---|
| ESC | `WindowSystem` (engine) | Posts QUIT, exits |
| `=` / keypad `+` | `TimeControls` (antsim) | Doubles `Chrono.time_scale`, up to x64 |
| `-` / keypad `-` | `TimeControls` (antsim) | Halves `Chrono.time_scale`, down to x1 |
| Mouse | nobody | Falls through unconsumed |

Event flow, in order: `Engine._handle_events` polls pygame; QUIT stops
the loop; remaining events go to systems in registration order (Chrono,
EventDispatcher, WindowSystem), then to the active mode's elements in
*reverse* registration order (`TimeControls`, then the WorldView
context, then `World` — which has no handler). First consumer wins.

> **Known wart:** `WindowSystem` consuming ESC is a system making a
> gameplay decision — flagged to move out of the engine layer
> eventually.

## Architecture

`AntScaffold` registers the `WindowSystem` and sets `AntGameMode`,
which assembles the active configuration and owns three elements:
`World` (spatial simulation, no pygame), a `WidgetContext` wrapping
`WorldView` (rendering only), and `TimeControls` (input only).

`AntGameMode` is the **composition root**: the one place lineage and
world config is read and turned into objects. `Population`, `World`,
`LineageStore`, and the mutation strategies are fully parameterized
through their constructors, so multiple differently-tuned populations
can be built side by side. (Physics and energy constants are still
global config; energy is slated to move onto `Species`.)

Module responsibilities: `food.py` and `creature.py` hold the
entities; `population.py` owns the GA lifecycle (genomes, trials,
scoring, breeding, persistence); `world.py` owns space and physics,
ticked by the engine. World and Population meet at exactly one seam:
World reports a fitness list per trial, Population hands back genomes
to spawn.

Creatures and food are `GameElement` children of the World, so every
inhabitant lives in the element tree with managed lifecycle. They are
passive there (`updatable=False`): World steps creatures itself, in
genome order, from `_on_fixed_update` — the world owns space and
physics, and scoring depends on that ordering. World's typed lists
(`creatures`, `foods`) stay the authoritative views; the child list
mirrors them exactly. On respawn, World tears down the outgoing
children and sets up the incoming ones (`add_child` never calls
`set_up` — the initial spawn instead rides the sealed `set_up()`
cascade).

Simulation stepping uses the engine's fixed-update phase: AntScaffold
calls `chrono.enable_fixed_step(FIXED_DT)`, Chrono schedules
`time_scale` sub-steps per frame, and the engine loop cascades each
one into `World._on_fixed_update`. Fast-forward is therefore a Chrono
property; nothing in the simulation owns its own stepping loop.

A **Species** (`species.py`) is a named archetype bundling six
pluggable axes; genome length is derived from the combination:

- **Senses** (`senses.py`) — produce the brain's input. Two families:
  flat suites (`Senses`) emit a fixed vector for MLP/RNN brains; set
  suites (`EntitySenses`) emit a variable-size set of egocentric
  per-entity tuples plus a fixed extras vector, for set-pooling
  brains. Entity kinds are tagged by `kind_tag(name)` — a stable hash
  scalar with no designed meaning, so similar-looking tags are
  ambiguity brains must learn to resolve. One shared instance per
  species; must be stateless.
- **Brain** (`brain.py`) — a `BrainSpec` (MLP, Elman RNN, or
  `SetBrainSpec`) built per-creature from a flat float genome.
  Recurrent state lives on the instance and resets each spawn.
  `SetBrain` runs every entity tuple through one shared evolved
  encoder and sum-pools the results: fixed-size brain input from any
  entity count, permutation-invariant, and clusters read louder than
  singletons. `WhiskerConvBrain` instead bins entities into a circular
  retina of direction cells and slides one shared kernel over it — a
  true convolution along bearing, so distance-and-direction is
  geometry rather than something the network must disentangle.
  `AttentionBrain` pools by learned-query softmax attention: queries
  select which entities matter instead of summing everything, with a
  learned null token keeping the pool density-sensitive. Specs
  receive the senses object, so a mismatched senses/brain pairing
  fails loudly at assembly.
- **Motors** (`motors.py`) — turn brain outputs into movement and
  report effort for energy drain. Shared instance; must be stateless
  (per-creature motion state lives on the `Creature`).
- **Mutation strategy** (`mutation.py`) — how mutation strength is
  steered across generations. Held as a *class* (strategies carry
  per-lineage state), instantiated privately by each `Population`.
  Defaults to `static`.
- **Crossover strategy** (`crossover.py`) — how two parents recombine.
  Held as an instance (strategies are stateless). Structure-aware
  strategies work from the brain spec's segment map
  (`BrainSpec.genome_segments`): named gene-index groups, one per
  co-adapted module. Defaults to `uniform`.
- **Fitness policy** (`fitness.py`) — how a finished trial is scored
  for selection, from the counters Creature accumulates (food, time
  alive, energy spent/absorbed/integral, neighbor stats). Stateless
  instance. Defaults to `food_total`, the original formula; the
  alternatives are trial-length invariant. Selection is tournament
  (rank-based), so a policy changes what is selected for, not how
  strongly. The `grouping`/`spacing` policies are survival-gated
  (lexicographic): any trial survivor outranks every casualty, and
  the style bonus only sorts survivors.

Species are defined in `config/species.ini` (one section each; format
documented in `config/README.md`) and loaded by
`species.load_species()`, which validates type names, parameter names,
and values at startup. Select the active one with `SPECIES` in
`config.py`. The shipped roster:

| name | senses | motors | brain |
|---|---|---|---|
| `ant` | food compass | direct drive | MLP (5, 6, 2) — 50 genes |
| `beetle` | compass + own speed | momentum + drag | MLP |
| `wasp` | whisker wedges + wall | direct drive | MLP |
| `mantis` | food compass | direct drive | RNN, 8 hidden |
| `dragonfly` | entity vision (omni) | direct drive | set-pooling, 4 lanes — 82 genes |
| `lacewing` | entity vision (omni) | direct drive | whisker convolution: 8 whiskers, 3-wide kernel, 4 filters — 258 genes |
| `orbweaver` | entity vision (omni) | direct drive | attention pooling: 4 queries, width 4, null token — 198 genes |
| `termite` | entity vision (omni) | direct drive | the orbweaver, selected for company: survival-gated `grouping` fitness |
| `stagbeetle` | entity vision + own speed | momentum + drag | set-pooling into an RNN core, 8 hidden — 174 genes, self-adaptive sigma |
| `hornet` | entity vision + own speed | momentum + drag | stagbeetle scaled up: 8 lanes, 16 hidden — 538 genes, self-adaptive sigma |

**No-food semantics:** senses represent "nothing" the same way they
represent "out of range" — whisker wedges read 0.0 (silence), the
compass reads a zero bearing vector with a saturated distance channel.
`World.nearest_food` returns `None` when no food exists.

## Simulation model

- Fixed timestep (`FIXED_DT`) via the engine's fixed-update phase;
  Chrono runs `time_scale` ticks per rendered frame, so wall-clock
  frame rate never affects behavior.
- Each tick is a **simultaneous step**, run in phases: every creature
  perceives the same world state, then every creature acts on what it
  perceived, then eating is resolved. No creature sees the
  consequences of another's action within its own tick, so position in
  the creature list confers no advantage.
- Energy drains passively plus per-thrust; eating restores it; zero is
  death. A trial ends on timer expiry or total extinction.
- **Food is rival but divisible.** A creature claims the nearest pellet
  within `EAT_DISTANCE` (at most one per tick); a pellet is worth
  `FOOD_ENERGY` however many reach it, so `n` claimants take
  `FOOD_ENERGY / n` each, and `Creature.food_eaten` is fractional to
  match. Crowding therefore costs proportionally — which is what lets
  dispersal be something evolution can discover. No tie-break exists
  or is needed: within a tick there is no "first".
- Each generation = `TRIALS_PER_GENERATION` trials (same genomes,
  fresh spawns); fitness is the per-trial average, which suppresses
  spawn-luck noise and re-scores elites every generation.
- Breeding (`evolution.py`): elitism, tournament selection,
  strategy-owned crossover (`uniform` per-gene mixing, `sbx` per-gene
  blending, or `modular` single-point splits along brain module
  lines), gaussian mutation with occasional gene resets. Crossover
  never changes genome length, so switching strategies keeps saves
  valid.
- Mutation strength is governed by a `MutationStrategy`
  (`mutation.py`), part of the species definition (its `mutation`
  field, a zero-arg factory — the class itself, or
  `functools.partial` to bake in tuning): `StaticMutation` (fixed
  sigma), `AnnealedMutation` (sigma shrinks after fitness records,
  bursts after a stall window), or `SelfAdaptiveMutation` (each
  genome carries its own sigma gene, tuned by selection). All tuning
  is constructor parameters with the standard defaults in
  `mutation.py`. Strategies own the genome layout — a gene-carrying
  strategy like self-adaptive lengthens the genome (starting the
  lineage fresh) and Population strips its genes before brains are
  built, so any strategy composes with any brain type. Exactly one
  strategy is active per lineage; annealing and self-adaptation both
  steer sigma and must not be combined.

## Files on disk (`saves/`, gitignored)

- `antsim_population_<species>.json` — per-species resumable save
  slots: current genomes, generation counter, species tag (written as
  `"species"`; the pre-rename `"organism"` tag is still read).
  Overwritten each generation end; fixed size. Lineages never touch
  each other's slots; deleting one resets that lineage. Saves whose
  species or genome length don't match are ignored. The pre-slot file
  name (`antsim_population.json`) is still read as a legacy fallback
  but never written.
- `fitness_<species>.csv` — append-only log, one row per generation
  (`generation,best,avg`). Never rewritten or invalidated; survives
  resets and topology changes. The in-game graph is rebuilt from the
  contiguous tail of this log on startup, so a generation-number jump
  downward in the file marks a lineage reset.

Persistence write failures are logged and swallowed — a locked file
cannot crash a long run.

## Known flags / future work

- **Performance ceiling:** `nearest_food` and sensing are O(foods) per
  creature per tick in pure Python; high time scales will fall short
  of their nominal speed before anything breaks. Fix: spatial grid or
  vectorization.
- **Energy budget is global config** but is arguably a body property
  that belongs on `Species`.
- **Index-coupled ordering contract** between `World.creatures` and
  `Population`'s genome/fitness lists — documented with warnings in
  both files; re-key by creature if trial logic grows.
- **`WindowSystem` ESC handling** belongs outside the engine's window
  system (see input routing above).
