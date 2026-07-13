"""
Tunable simulation constants for AntSim.

Grouped by concern: population, movement, energy economy, sensing,
and genetic-algorithm parameters. Tweak freely — everything downstream
reads from here.
"""

# Simulation timing
# The world advances in fixed ticks regardless of frame rate. At
# TIME_SCALE 1 and 60 fps this matches real time; higher scales run
# that many ticks per rendered frame (fast-forward). Adjust live with
# the =/- keys.
FIXED_DT = 1.0 / 60.0
TIME_SCALE_DEFAULT = 1
TIME_SCALE_MAX = 64

# Population
CREATURE_COUNT = 24
FOOD_COUNT = 45

# Generation lifecycle
GENERATION_SECONDS = 30.0

# Movement
MAX_SPEED = 140.0       # px/s at full thrust
TURN_RATE = 4.0         # rad/s at full turn output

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

# Sensing
VISION_RANGE = 400.0    # distance normalization for the brain's food-distance input

# Genetic algorithm
ELITE_COUNT = 2         # top genomes copied unchanged into the next generation
TOURNAMENT_K = 3        # tournament size for parent selection
MUTATION_RATE = 0.15    # per-gene chance of gaussian perturbation
MUTATION_SIGMA = 0.4    # stddev of gaussian perturbation
RESET_RATE = 0.02       # per-gene chance of full re-randomization
