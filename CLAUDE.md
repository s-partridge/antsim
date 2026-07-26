# Project Guidelines

## What this repo is

A fork of BeatClicker adapted into **AntSim**, a genetic-algorithm creature simulator. The reusable engine (`src/beatclicker/engine/`) is shared. Active development happens in `src/antsim/` — see `docs/antsim.md` for its architecture, controls, input routing, and known flags.

```bash
# Run AntSim (the active project)
poetry run antsim

# Run the original BeatClicker (dormant; needs FluidSynth)
poetry run python -m beatclicker.main

# Run tests
poetry run pytest
```

AntSim state lives in `saves/` (gitignored):
 - `antsim_population_<organism>.json`: per-organism resumable save slots.
 - `fitness_<organism>.csv`: append-only fitness logs.
Treat them as user data, never delete or overwrite them in tooling.

## Testing Policy

NEVER attempt to run tests or verification commands more than once. If the first attempt fails or produces unexpected output, stop and ask the user. Do not iterate on command variations.

Do NOT write inline Python scripts (`poetry run python -c "..."`) for verification. This is throwaway code and a waste of time. To verify code works, either:
1. Trust the code
2. Run the actual game
3. Write proper pytest tests if verification is truly needed

## Environment

This is a Poetry-managed Python 3.12 project.

### Project Structure

- `src/antsim/` - AntSim source code (active project)
- `docs/` - Documentation, including `antsim.md`
- `config/` - Simulation configuration files (for now, just species and a README for their configuration)
- `saves/` - If present, contains population files with fitness logs for each species
- `assets/` - Audio files, soundfonts (BeatClicker only)

## Editing

When making multiple edits to the same file, batch them into a single Edit call where possible. Reading a file, making one small edit, reading again, making another edit wastes tokens.

## Git

NEVER use `git add -A` or `git add .`. Always specify file names explicitly to avoid committing untracked files.

## Dependencies

- `BeatClicker` - Game engine on which antsim is built, Imported as Poetry dependency
- `pyfluidsynth` - MIDI audio synthesis (requires FluidSynth library installed on system), used by BeatClicker
