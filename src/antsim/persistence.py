"""
Saving and loading evolved populations.

The World writes the freshly bred population to a JSON file at the end
of every generation, and loads it back on startup so evolution resumes
where it left off instead of restarting from random genomes.

Saves are validated on load: a file whose genome length doesn't match
the current brain topology is ignored with a warning rather than
crashing.

Alongside the (overwritten, fixed-size) save file, an append-only
per-species CSV records one fitness row per generation. It is never
rewritten or invalidated, so it survives topology changes and lineage
resets that would discard the save. It is also the source the in-game
fitness graph is rebuilt from on startup.

Write failures are logged and swallowed: a locked file or disk hiccup
must not crash a long evolution run. The next generation end retries
naturally.

Consumers hold a LineageStore, which binds these functions to concrete
directories and enable flags — nothing downstream of assembly reads
global config to find its files.

Classes:
    LineageStore: The module's functions bound to directories and flags

Functions:
    save_population: Write a population snapshot to disk
    load_population: Read a snapshot back, or None if absent/invalid
    append_fitness_entry: Append one generation's stats to the CSV log
    load_fitness_history: Rebuild graph history from the CSV log
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1

# Save name from before per-species slots; still read as a fallback
# so old lineages keep loading. Never written to anymore.
LEGACY_SAVE_NAME = "antsim_population.json"

# JSON tag naming the species a save belongs to, and the name that tag
# carried before the Organism -> Species rename. Old saves keep loading;
# new saves are written with the current key only.
SPECIES_KEY = "species"
LEGACY_SPECIES_KEY = "organism"


def _save_path(save_dir: str | Path, species: str) -> Path:
    """
    Per-species save slot path.

    :param save_dir: Directory holding the save files
    :type save_dir: str or Path
    :param species: Species name; determines the file name
    :type species: str
    :returns: The species' save file path
    :rtype: Path
    """
    return Path(save_dir) / f"antsim_population_{species}.json"


def save_population(
    save_dir: str | Path,
    species: str,
    generation: int,
    genomes: list[list[float]],
    best_fitness: float,
    avg_fitness: float,
) -> None:
    """
    Write a population snapshot to the species' save slot.

    Each species has its own slot, so lineages never overwrite each
    other. Creates parent directories as needed. Writes to a temp file
    first and renames into place, so a kill mid-write can't leave a
    torn save.

    :param save_dir: Directory holding the save files
    :type save_dir: str or Path
    :param species: Name of the species this population belongs to
    :type species: str
    :param generation: Generation number of the saved population
    :type generation: int
    :param genomes: The population's genomes
    :type genomes: list[list[float]]
    :param best_fitness: Best fitness of the generation just finished
    :type best_fitness: float
    :param avg_fitness: Average fitness of the generation just finished
    :type avg_fitness: float
    """
    payload = {
        "version": FORMAT_VERSION,
        SPECIES_KEY: species,
        "generation": generation,
        "genome_length": len(genomes[0]),
        "best_fitness": best_fitness,
        "avg_fitness": avg_fitness,
        "genomes": genomes,
    }

    try:
        destination = _save_path(save_dir, species)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".tmp")
        temp.write_text(json.dumps(payload))
        temp.replace(destination)
    except OSError as exc:
        logger.warning("Failed to write save for %s: %s", species, exc)


def load_population(
    save_dir: str | Path, expected_genome_length: int, species: str
) -> tuple[int, list[list[float]]] | None:
    """
    Read a population snapshot from the species' save slot.

    Falls back to the legacy shared-slot file name if the per-species
    slot doesn't exist (the species tag and genome length are still
    validated, so a legacy save belonging to a different species is
    rejected as usual).

    Returns None (with a logged warning where relevant) if no file is
    found, or it is unreadable, from a different species, or was saved
    with a different brain topology. The species tag is read under its
    pre-rename key too, and saves from before tagging (no tag at all)
    are accepted if the genome length matches; other legacy keys from
    older formats (such as embedded history) are ignored.

    :param save_dir: Directory holding the save files
    :type save_dir: str or Path
    :param expected_genome_length: Genome length the current topology needs
    :type expected_genome_length: int
    :param species: Name of the currently active species
    :type species: str
    :returns: (generation, genomes), or None if no usable save exists
    :rtype: tuple[int, list[list[float]]] or None
    """
    source = _save_path(save_dir, species)
    if not source.exists():
        source = Path(save_dir) / LEGACY_SAVE_NAME
    if not source.exists():
        return None

    try:
        payload = json.loads(source.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Ignoring unreadable save %s: %s", source, exc)
        return None

    saved_species = payload.get(SPECIES_KEY, payload.get(LEGACY_SPECIES_KEY))
    if saved_species is not None and saved_species != species:
        logger.warning(
            "Ignoring save %s: belongs to species %r, active species "
            "is %r — starting fresh",
            source,
            saved_species,
            species,
        )
        return None

    if payload.get("genome_length") != expected_genome_length:
        logger.warning(
            "Ignoring save %s: genome length %s does not match current "
            "topology (%d) — starting fresh",
            source,
            payload.get("genome_length"),
            expected_genome_length,
        )
        return None

    genomes = payload.get("genomes")
    if not isinstance(genomes, list) or not genomes:
        logger.warning("Ignoring save %s: no genomes found", source)
        return None

    return int(payload.get("generation", 0)), genomes


def append_fitness_entry(
    log_dir: str | Path,
    species: str,
    generation: int,
    best_fitness: float,
    avg_fitness: float,
    pellets_avg: float = 0.0,
) -> None:
    """
    Append one generation's fitness stats to the species' CSV log.

    Creates the file (with a header row) and parent directories on
    first use. The log is append-only — nothing in the sim ever
    rewrites or deletes it. Logs written before the pellets_avg column
    existed keep their three-column header; new rows simply carry four
    fields, which the history loader tolerates either way.

    :param log_dir: Directory holding the per-species log files
    :type log_dir: str or Path
    :param species: Species name; determines the file name
    :type species: str
    :param generation: The generation that just finished
    :type generation: int
    :param best_fitness: Best fitness of that generation
    :type best_fitness: float
    :param avg_fitness: Average fitness of that generation
    :type avg_fitness: float
    :param pellets_avg: Mean pellets per creature per second — a
                        policy-independent yardstick, comparable
                        across fitness policies and trial lengths
    :type pellets_avg: float
    """
    try:
        path = Path(log_dir) / f"fitness_{species}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as log:
            if write_header:
                log.write("generation,best,avg,pellets_avg\n")
            log.write(
                f"{generation},{best_fitness:.4f},{avg_fitness:.4f},"
                f"{pellets_avg:.6f}\n"
            )
    except OSError as exc:
        logger.warning("Failed to append fitness log for %s: %s", species, exc)


def load_fitness_history(
    log_dir: str | Path, species: str, before_generation: int
) -> list[tuple[float, float]]:
    """
    Rebuild the fitness-graph history from the species' CSV log.

    Returns the trailing run of log rows whose generation numbers are
    contiguous and end exactly at before_generation - 1 — the stretch
    belonging to the population being resumed. Rows from before a
    lineage reset no longer line up with the save's generation counter
    and are excluded automatically, as are rows newer than the save
    (possible after a torn shutdown) and duplicate rows from replayed
    generations.

    :param log_dir: Directory holding the per-species log files
    :type log_dir: str or Path
    :param species: Species name; determines the file name
    :type species: str
    :param before_generation: The resumed save's generation counter;
                              history ends at the generation before it
    :type before_generation: int
    :returns: (best, avg) pairs oldest-first; empty if nothing lines up
    :rtype: list[tuple[float, float]]
    """
    path = Path(log_dir) / f"fitness_{species}.csv"
    if not path.exists():
        return []

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.warning("Failed to read fitness log for %s: %s", species, exc)
        return []

    rows: list[tuple[int, float, float]] = []
    for line in lines[1:]:  # skip header
        parts = line.split(",")
        # Three columns is the pre-pellets_avg format; four is current.
        # The graph only needs the first three either way.
        if len(parts) not in (3, 4):
            continue
        try:
            rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError:
            continue

    history: list[tuple[float, float]] = []
    expected = before_generation - 1
    for generation, best, avg in reversed(rows):
        if generation >= before_generation:
            continue  # newer than the save (torn shutdown); not ours
        if generation == expected + 1:
            continue  # duplicate row from a replayed generation
        if generation != expected:
            break  # gap: rows beyond this belong to an older lineage
        history.append((best, avg))
        expected -= 1

    history.reverse()
    return history


class LineageStore:
    """
    Disk persistence bound to concrete directories and enable flags.

    A thin injectable wrapper over this module's functions: Population
    talks to a store instead of reading global config, so two
    populations can save to different places (or one to nowhere, as
    tests do). Disabled flags turn the corresponding writes into
    no-ops; reads are never gated, matching the long-standing behavior
    that an existing save still resumes even while saving is off.
    """

    def __init__(
        self,
        save_dir: str | Path,
        log_dir: str | Path,
        save_enabled: bool = True,
        log_enabled: bool = True,
    ) -> None:
        """
        Initialize the store.

        :param save_dir: Directory holding population save slots
        :type save_dir: str or Path
        :param log_dir: Directory holding fitness CSV logs
        :type log_dir: str or Path
        :param save_enabled: Whether save_population writes anything
        :type save_enabled: bool
        :param log_enabled: Whether append_fitness_entry writes anything
        :type log_enabled: bool
        """
        self._save_dir = save_dir
        self._log_dir = log_dir
        self._save_enabled = save_enabled
        self._log_enabled = log_enabled

    def save_population(
        self,
        species: str,
        generation: int,
        genomes: list[list[float]],
        best_fitness: float,
        avg_fitness: float,
    ) -> None:
        """Write a population snapshot; no-op if saving is disabled."""
        if self._save_enabled:
            save_population(
                self._save_dir, species, generation, genomes,
                best_fitness, avg_fitness,
            )

    def load_population(
        self, expected_genome_length: int, species: str
    ) -> tuple[int, list[list[float]]] | None:
        """Read a population snapshot back, or None if absent/invalid."""
        return load_population(self._save_dir, expected_genome_length, species)

    def append_fitness_entry(
        self,
        species: str,
        generation: int,
        best_fitness: float,
        avg_fitness: float,
        pellets_avg: float = 0.0,
    ) -> None:
        """Append one generation's stats; no-op if logging is disabled."""
        if self._log_enabled:
            append_fitness_entry(
                self._log_dir, species, generation, best_fitness,
                avg_fitness, pellets_avg,
            )

    def load_fitness_history(
        self, species: str, before_generation: int
    ) -> list[tuple[float, float]]:
        """Rebuild graph history from the species' CSV log."""
        return load_fitness_history(self._log_dir, species, before_generation)
