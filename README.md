# AntSim

A genetic-algorithm creature simulator. Small neural-network brains evolve across generations to find food, built on top of the BeatClicker engine (consumed here as an external dependency, not vendored source).

## Requirements

- Python 3.12+
- Poetry

## Installation

```bash
poetry install
```

## Running

```bash
poetry run antsim   # or: poetry run python -m antsim.main
poetry run pytest   # test suite
```

## Controls

| Input | Effect |
|---|---|
| ESC | Exit |
| `=` / keypad `+` | Speed up simulation time (up to x64) |
| `-` / keypad `-` | Slow down simulation time (down to x1) |

## Project Structure

```
src/antsim/
├── main.py               # Entry point
├── scaffold.py           # Wires antsim systems into the engine
├── game_mode.py          # Composition root: world, view, controls
├── world.py              # Spatial simulation and physics
├── population.py         # GA lifecycle: genomes, trials, breeding
├── creature.py, food.py  # Simulated entities
├── brain.py              # Neural-network brains
├── senses.py, motors.py  # Brain inputs/outputs
├── species.py            # Named archetypes bundling brain/sense/fitness axes
├── fitness.py, crossover.py, mutation.py, evolution.py
├── persistence.py        # Save/resume state (saves/)
└── world_view.py         # Rendering
```

The engine itself (`beatclicker.engine`) is pulled in as a Poetry git dependency on the BeatClicker repo; see `pyproject.toml`.

See `docs/antsim.md` for architecture details, input routing, and known flags.
