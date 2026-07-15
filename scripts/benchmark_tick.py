"""
Headless tick-rate benchmark for AntSim.

Runs each species' World for a fixed number of fixed-update ticks with
no rendering and no persistence, reporting the tick rate it sustains.
Divide by 60 (the nominal tick rate) and you have the fast-forward
multiplier the machine can actually hold — the number the =/- keys are
asking for.

This measures the simulation only. A live run also renders every frame
and shares the CPU with pygame, so real-world speed lands lower; treat
these as an upper bound and a way to compare code changes.

Deterministic and constant-load: same seed, same tick count, same
world size, and energy drain switched off so the full creature roster
stays alive for the whole run (see main). Numbers are therefore
comparable across commits. Persistence is pointed at a throwaway
directory — the benchmark never touches saves/.

    poetry run python scripts/benchmark_tick.py
"""

import random
import tempfile
import time

from antsim import config
from antsim.persistence import LineageStore
from antsim.population import Population
from antsim.species import load_species
from antsim.world import World

# 600 ticks = 10 simulated seconds. Long enough to be representative,
# short enough that starvation hasn't thinned the population (a full
# energy bar lasts ~16s), so every tick measures a full creature load.
TICKS = 600
REPEATS = 3
SEED = 1234

# Matches the live window; the world is the window in AntSim.
WORLD_WIDTH = 1000
WORLD_HEIGHT = 800

NOMINAL_TICK_RATE = 60


def _build_world(species, store):
    """
    Assemble a fresh World for one benchmark run.

    Mirrors AntGameMode's composition, but with a trial length long
    enough that no trial ends mid-benchmark — breeding and respawning
    are not what we're measuring.

    :param species: The archetype to run
    :type species: Species
    :param store: Throwaway persistence
    :type store: LineageStore
    :returns: A set-up World ready to tick
    :rtype: World
    """
    population = Population(
        species,
        store,
        size=config.CREATURE_COUNT,
        trials_per_generation=config.TRIALS_PER_GENERATION,
        elite_count=config.ELITE_COUNT,
        tournament_k=config.TOURNAMENT_K,
    )
    world = World(
        WORLD_WIDTH,
        WORLD_HEIGHT,
        population,
        food_count=config.FOOD_COUNT,
        generation_seconds=1e6,
    )
    world.set_up()
    return world


def benchmark(species, store):
    """
    Time TICKS fixed updates, best of REPEATS.

    Best-of rather than mean: the fastest run is the one least
    disturbed by other processes, which makes it the most stable
    number to compare across commits.

    :param species: The archetype to run
    :type species: Species
    :param store: Throwaway persistence
    :type store: LineageStore
    :returns: (ticks per second, creatures alive at the end)
    :rtype: tuple[float, int]
    """
    best_rate = 0.0
    alive = 0

    for _ in range(REPEATS):
        random.seed(SEED)
        world = _build_world(species, store)

        start = time.perf_counter()
        for _ in range(TICKS):
            world._on_fixed_update(config.FIXED_DT)
        elapsed = time.perf_counter() - start

        best_rate = max(best_rate, TICKS / elapsed)
        alive = world.alive_count
        world.tear_down()

    return best_rate, alive


def main() -> None:
    """Benchmark every species in the registry and print a table."""
    # Starvation would thin the population mid-run, and dead creatures
    # are skipped — so the tick would get cheaper as it went, and any
    # change that perturbs float results (vectorizing a sum, say)
    # would shift the death trajectory and make before/after numbers
    # incomparable. Switching energy drain off holds every creature
    # alive for the whole run: constant full load, stable comparison.
    config.ENERGY_DRAIN = 0.0
    config.ENERGY_MOVE_DRAIN = 0.0

    registry = load_species(config.SPECIES_FILE)
    temp_dir = tempfile.mkdtemp(prefix="antsim_benchmark_")
    store = LineageStore(temp_dir, temp_dir, save_enabled=False, log_enabled=False)

    print(
        f"{config.CREATURE_COUNT} creatures, {config.FOOD_COUNT} food, "
        f"{TICKS} ticks, best of {REPEATS}\n"
    )
    print(f"{'species':<12}{'genes':>7}{'ticks/s':>10}{'max speed':>11}{'alive':>8}")
    print("-" * 48)

    for name, species in registry.items():
        rate, alive = benchmark(species, store)
        multiplier = int(rate // NOMINAL_TICK_RATE)
        print(
            f"{name:<12}{species.genome_length:>7}{rate:>10,.0f}"
            f"{'x' + str(multiplier):>11}{alive:>5}/{config.CREATURE_COUNT}"
        )


if __name__ == "__main__":
    main()
