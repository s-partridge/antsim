"""
Entry point for BeatClicker.

This module initializes PyGame and launches the main game loop via the
BCScaffold, which wires BeatClicker configuration into the engine.

Entry Point:
- main(): Initialize PyGame and start the game
"""

import sys

import pygame

from beatclicker.core.bc_scaffold import BCScaffold
from beatclicker.engine import engine


def main() -> None:
    """
    Initialize PyGame and start the game.

    Creates a BCScaffold to bootstrap the engine with BeatClicker-specific
    systems and the starting game mode, then runs the main loop.
    """
    pygame.init()

    scaffold = BCScaffold()
    scaffold.build(engine)
    engine.run()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
