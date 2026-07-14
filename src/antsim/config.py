"""
Tunable simulation constants for AntSim.

Grouped by concern: population, movement, energy economy, sensing,
and genetic-algorithm parameters. Tweak freely — everything downstream
reads from here.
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
# Which creature archetype to simulate. Definitions live in the
# SPECIES registry in species.py — each bundles senses, motors, brain
# topology, and a mutation strategy (and therefore its own genome
# format; switching species leaves a mismatched save file ignored).
SPECIES = "ant"

# Population
CREATURE_COUNT = 24
FOOD_COUNT = 45

# Generation lifecycle
# Each generation runs TRIALS_PER_GENERATION trials: the same genomes
# respawn at fresh random positions and a genome's fitness is its
# average across trials. More trials = less spawn-luck noise in
# selection, at the cost of proportionally longer generations.
GENERATION_SECONDS = 30.0
TRIALS_PER_GENERATION = 1

# Geometry
CREATURE_RADIUS = 6
FOOD_RADIUS = 4
EAT_DISTANCE = 10.0     # center-to-center distance to consume food

# Energy economy
ENERGY_START = 100.0
ENERGY_MAX = 150.0
ENERGY_DRAIN = 6.0      # passive drain per second
ENERGY_MOVE_DRAIN = 8.0  # additional drain per second at full thrust
FOOD_ENERGY = 50.0      # energy gained per food eaten

# Genetic algorithm
ELITE_COUNT = 2         # top genomes copied unchanged into the next generation
TOURNAMENT_K = 3        # tournament size for parent selection
MUTATION_RATE = 0.15    # per-gene chance of gaussian perturbation
MUTATION_SIGMA = 0.4    # stddev of gaussian perturbation (base value)
RESET_RATE = 0.02       # per-gene chance of full re-randomization

# Mutation strategy tuning
# Which strategy a species breeds with is part of its definition (the
# mutation field in species.py); these are the knobs the strategy
# classes in mutation.py read:
#   static        - fixed MUTATION_SIGMA (the original behavior)
#   annealed      - sigma shrinks after a fitness record, grows during
#                   stagnation, bursts after ANNEAL_WINDOW flat gens
#   self_adaptive - each genome carries its own sigma gene, tuned by
#                   selection (adds a gene: old saves start fresh)

# Annealed strategy
ANNEAL_WINDOW = 15        # stalled generations before a burst
ANNEAL_MIN_FACTOR = 0.25  # sigma factor right after a new record
ANNEAL_BURST_FACTOR = 3.0  # sigma factor once fully stalled

# Self-adaptive strategy
SELF_ADAPT_TAU = 0.2    # log-normal step size for the sigma gene
SIGMA_FLOOR = 0.02      # collapse guard for self-adapted sigma
SIGMA_CEIL = 1.0        # runaway guard for self-adapted sigma
