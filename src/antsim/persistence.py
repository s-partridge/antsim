"""
Saving and loading evolved populations.

The World writes the freshly bred population to a JSON file at the end
of every generation, and loads it back on startup so evolution resumes
where it left off instead of restarting from random genomes.

Saves are validated on load: a file whose genome length doesn't match
the current brain topology (e.g. after changing LAYER_SIZES) is ignored
with a warning rather than crashing.

Alongside the (overwritten) save file, an append-only per-organism CSV
records one fitness row per generation. It is never rewritten or
invalidated, so it survives topology changes and lineage resets that
would discard the save.

Functions:
    save_population: Write a population snapshot to disk
    load_population: Read a snapshot back, or None if absent/invalid
    append_fitness_entry: Append one generation's stats to the CSV log
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1


def save_population(
    path: str | Path,
    organism: str,
    generation: int,
    genomes: list[list[float]],
    best_fitness: float,
    avg_fitness: float,
    history: list[tuple[float, float]],
) -> None:
    """
    Write a population snapshot to disk.

    Creates parent directories as needed. Writes to a temp file first
    and renames into place, so a kill mid-write can't leave a torn save.

    :param path: Destination file path
    :type path: str or Path
    :param organism: Name of the organism this population belongs to
    :type organism: str
    :param generation: Generation number of the saved population
    :type generation: int
    :param genomes: The population's genomes
    :type genomes: list[list[float]]
    :param best_fitness: Best fitness of the generation just finished
    :type best_fitness: float
    :param avg_fitness: Average fitness of the generation just finished
    :type avg_fitness: float
    :param history: Per-generation (best, avg) fitness pairs, oldest first
    :type history: list[tuple[float, float]]
    """
    payload = {
        "version": FORMAT_VERSION,
        "organism": organism,
        "generation": generation,
        "genome_length": len(genomes[0]),
        "best_fitness": best_fitness,
        "avg_fitness": avg_fitness,
        "history": history,
        "genomes": genomes,
    }

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(payload))
    temp.replace(destination)


def load_population(
    path: str | Path, expected_genome_length: int, organism: str
) -> tuple[int, list[list[float]], list[tuple[float, float]]] | None:
    """
    Read a population snapshot from disk.

    Returns None (with a logged warning where relevant) if the file is
    missing, unreadable, from a different organism, or was saved with a
    different brain topology. Saves from before organism tagging (no
    "organism" key) or before fitness history are accepted; missing
    history loads as an empty list.

    :param path: Save file path
    :type path: str or Path
    :param expected_genome_length: Genome length the current topology needs
    :type expected_genome_length: int
    :param organism: Name of the currently active organism
    :type organism: str
    :returns: (generation, genomes, history), or None if no usable save exists
    :rtype: tuple[int, list[list[float]], list[tuple[float, float]]] or None
    """
    source = Path(path)
    if not source.exists():
        return None

    try:
        payload = json.loads(source.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Ignoring unreadable save %s: %s", source, exc)
        return None

    saved_organism = payload.get("organism")
    if saved_organism is not None and saved_organism != organism:
        logger.warning(
            "Ignoring save %s: belongs to organism %r, active organism "
            "is %r — starting fresh",
            source,
            saved_organism,
            organism,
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

    history = [
        (float(best), float(avg)) for best, avg in payload.get("history", [])
    ]

    return int(payload.get("generation", 0)), genomes, history


def append_fitness_entry(
    log_dir: str | Path,
    organism: str,
    generation: int,
    best_fitness: float,
    avg_fitness: float,
) -> None:
    """
    Append one generation's fitness stats to the organism's CSV log.

    Creates the file (with a header row) and parent directories on
    first use. The log is append-only — nothing in the sim ever
    rewrites or deletes it.

    :param log_dir: Directory holding the per-organism log files
    :type log_dir: str or Path
    :param organism: Organism name; determines the file name
    :type organism: str
    :param generation: The generation that just finished
    :type generation: int
    :param best_fitness: Best fitness of that generation
    :type best_fitness: float
    :param avg_fitness: Average fitness of that generation
    :type avg_fitness: float
    """
    path = Path(log_dir) / f"fitness_{organism}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as log:
        if write_header:
            log.write("generation,best,avg\n")
        log.write(f"{generation},{best_fitness:.4f},{avg_fitness:.4f}\n")
