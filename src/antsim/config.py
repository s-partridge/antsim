"""
Tunable simulation constants for AntSim.

Grouped by concern: population, movement, energy economy, sensing,
and genetic-algorithm parameters. Tweak freely.

Lineage and world parameters are read once, at assembly (AntGameMode
is the composition root; AntScaffold and main read the engine-level
values) — Population, World, and the mutation strategies take
everything through constructors, so multiple differently-tuned
populations can coexist. Mutation strategy tuning lives with the
strategies themselves (constructor defaults in mutation.py, overridden
per species). Physics and energy constants are still read globally;
energy is slated to move onto Species.
"""

# Reproducibility
# Seed for Python's RNG, applied at startup. None = different run
# every time; set an int for reproducible experiments.
SEED: int | None = None

# Persistence
# Each species gets its own save slot in SAVE_DIR
# (antsim_population_<species>.json), written at every generation end
# and loaded on startup so evolution resumes where it left off. Delete
# a species' file (or disable saving) to reset that lineage. Saves
# from a different brain topology are ignored automatically.
SAVE_ENABLED = True
SAVE_DIR = "saves"

# Append-only fitness log: one CSV per species, one row per
# generation. Unlike the save file it is never overwritten or
# invalidated, so it survives topology changes and lineage resets.
# The in-game fitness graph is rebuilt from this log on startup, so
# disabling it also means the graph starts empty each session.
FITNESS_LOG_ENABLED = True
FITNESS_LOG_DIR = "saves"

# Simulation timing
# The simulation advances in fixed ticks scheduled by the engine's
# Chrono (fixed stepping is enabled in AntScaffold). At time scale 1
# and 60 fps this matches real time; higher scales run that many ticks
# per rendered frame (fast-forward). Adjust live with the =/- keys.
FIXED_DT = 1.0 / 60.0
TIME_SCALE_MAX = 64

# Species
# Which creature archetype to simulate: a section name from the
# species file. Each section bundles senses, motors, brain topology,
# and a mutation strategy (and therefore its own genome format;
# switching species leaves a mismatched save file ignored). The file
# format is documented in config/README.md.
SPECIES_FILE = "config/species.ini"
SPECIES = "termite"

# Population
CREATURE_COUNT = 24
FOOD_COUNT = 45

# Generation lifecycle
# Each generation runs TRIALS_PER_GENERATION trials: the same genomes
# respawn at fresh random positions and a genome's fitness is its
# average across trials. More trials = less spawn-luck noise in
# selection, at the cost of proportionally longer generations.
GENERATION_SECONDS = 20.0
TRIALS_PER_GENERATION = 3

# Geometry
CREATURE_RADIUS = 6
FOOD_RADIUS = 4
EAT_DISTANCE = 10.0     # center-to-center distance to consume food

# Neighbor accounting (per-tick, feeds the grouping/spacing fitness
# policies). Not a boundary: the half-weight scale of the smooth
# R/(R+d) kernel — a peer weighs 1.0 at contact, 0.5 at this
# distance, fading toward zero with no cutoff, so nothing special
# happens at the value itself. Smaller = only tight packing counts;
# larger = loose association already scores.
NEIGHBOR_RADIUS = 60.0

# Energy economy
ENERGY_START = 100.0
ENERGY_MAX = 150.0
ENERGY_DRAIN = 4.0      # passive drain per second
ENERGY_MOVE_DRAIN = 12.0  # additional drain per second at full thrust
FOOD_ENERGY = 50.0      # energy gained per food eaten

# Genetic algorithm (selection)
# Mutation tuning is not here: how a species mutates — strategy and
# numbers — is part of its definition (the mutation field in
# species.py, defaults in mutation.py).
ELITE_COUNT = 2         # top genomes copied unchanged into the next generation
TOURNAMENT_K = 3        # tournament size for parent selection
