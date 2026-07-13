"""Tests for antsim population persistence."""

from antsim import persistence
from antsim.evolution import random_genome

GENOME_LENGTH = 50


def _save(path, genomes, organism="ant", generation=7, history=None):
    persistence.save_population(
        path,
        organism,
        generation,
        genomes,
        best_fitness=312.0,
        avg_fitness=88.5,
        history=history if history is not None else [],
    )


def test_round_trip(tmp_path):
    """Saved populations load back exactly: generation, genomes, and history."""
    path = tmp_path / "pop.json"
    genomes = [random_genome(GENOME_LENGTH) for _ in range(5)]
    history = [(100.0, 20.5), (312.0, 88.5)]

    _save(path, genomes, history=history)
    loaded = persistence.load_population(path, GENOME_LENGTH, "ant")

    assert loaded is not None
    generation, loaded_genomes, loaded_history = loaded
    assert generation == 7
    assert loaded_genomes == genomes
    assert loaded_history == history


def test_missing_file_returns_none(tmp_path):
    assert persistence.load_population(tmp_path / "nope.json", GENOME_LENGTH, "ant") is None


def test_organism_mismatch_returns_none(tmp_path):
    """A save from a different organism is rejected, not loaded."""
    path = tmp_path / "pop.json"
    _save(path, [random_genome(GENOME_LENGTH) for _ in range(3)], organism="beetle")

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None


def test_untagged_save_accepted_when_length_matches(tmp_path):
    """Old saves (no organism key, no history) still load if the topology fits."""
    import json

    path = tmp_path / "pop.json"
    genomes = [random_genome(GENOME_LENGTH) for _ in range(3)]
    path.write_text(json.dumps(
        {"version": 1, "generation": 4, "genome_length": GENOME_LENGTH, "genomes": genomes}
    ))

    loaded = persistence.load_population(path, GENOME_LENGTH, "ant")

    assert loaded is not None
    generation, _, history = loaded
    assert generation == 4
    assert history == []


def test_topology_mismatch_returns_none(tmp_path):
    """A save with a different genome length is rejected, not loaded."""
    path = tmp_path / "pop.json"
    _save(path, [random_genome(10) for _ in range(3)])

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None


def test_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "pop.json"
    path.write_text("{not valid json")

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None
