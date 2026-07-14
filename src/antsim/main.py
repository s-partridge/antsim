"""
Entry point for AntSim.

Initializes PyGame and launches the main loop via AntScaffold, which
wires AntSim configuration into the shared engine.

Entry Point:
- main(): Initialize PyGame and start the simulation
"""

import random
import sys

import pygame

from beatclicker.engine import engine

from antsim import config
from antsim.scaffold import AntScaffold


def main() -> None:
    """
    Initialize PyGame and start the simulation.

    Seeds the RNG if configured, then creates an AntScaffold to
    bootstrap the engine with the window system and the ant game mode,
    and runs the main loop.
    """
    if config.SEED is not None:
        random.seed(config.SEED)

    pygame.init()

    scaffold = AntScaffold()
    scaffold.build(engine)
    engine.run()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
