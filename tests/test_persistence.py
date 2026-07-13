"""Tests for antsim population persistence and the fitness log."""

from antsim import persistence
from antsim.evolution import random_genome

GENOME_LENGTH = 50


def _save(path, genomes, organism="ant", generation=7):
    persistence.save_population(
        path, organism, generation, genomes, best_fitness=312.0, avg_fitness=88.5
    )


def test_round_trip(tmp_path):
    """Saved populations load back exactly, including the generation number."""
    path = tmp_path / "pop.json"
    genomes = [random_genome(GENOME_LENGTH) for _ in range(5)]

    _save(path, genomes)
    loaded = persistence.load_population(path, GENOME_LENGTH, "ant")

    assert loaded is not None
    generation, loaded_genomes = loaded
    assert generation == 7
    assert loaded_genomes == genomes


def test_missing_file_returns_none(tmp_path):
    assert persistence.load_population(tmp_path / "nope.json", GENOME_LENGTH, "ant") is None


def test_organism_mismatch_returns_none(tmp_path):
    """A save from a different organism is rejected, not loaded."""
    path = tmp_path / "pop.json"
    _save(path, [random_genome(GENOME_LENGTH) for _ in range(3)], organism="beetle")

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None


def test_legacy_save_with_extra_keys_accepted(tmp_path):
    """Old saves (untagged, embedded history) still load if the topology fits."""
    import json

    path = tmp_path / "pop.json"
    genomes = [random_genome(GENOME_LENGTH) for _ in range(3)]
    path.write_text(json.dumps({
        "version": 1,
        "generation": 4,
        "genome_length": GENOME_LENGTH,
        "history": [[10.0, 5.0]],
        "genomes": genomes,
    }))

    loaded = persistence.load_population(path, GENOME_LENGTH, "ant")

    assert loaded is not None
    assert loaded[0] == 4


def test_topology_mismatch_returns_none(tmp_path):
    """A save with a different genome length is rejected, not loaded."""
    path = tmp_path / "pop.json"
    _save(path, [random_genome(10) for _ in range(3)])

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None


def test_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "pop.json"
    path.write_text("{not valid json")

    assert persistence.load_population(path, GENOME_LENGTH, "ant") is None


def test_fitness_log_appends_with_single_header(tmp_path):
    """The CSV log gets one header row, then appends a row per generation."""
    persistence.append_fitness_entry(tmp_path, "ant", 5, 120.0, 33.25)
    persistence.append_fitness_entry(tmp_path, "ant", 6, 150.5, 40.0)

    lines = (tmp_path / "fitness_ant.csv").read_text().splitlines()
    assert lines == [
        "generation,best,avg",
        "5,120.0000,33.2500",
        "6,150.5000,40.0000",
    ]


def test_fitness_log_is_per_organism(tmp_path):
    persistence.append_fitness_entry(tmp_path, "ant", 1, 10.0, 5.0)
    persistence.append_fitness_entry(tmp_path, "beetle", 1, 20.0, 8.0)

    assert (tmp_path / "fitness_ant.csv").exists()
    assert (tmp_path / "fitness_beetle.csv").exists()


def test_history_rebuilt_from_contiguous_log_tail(tmp_path):
    for gen, best, avg in [(0, 10.0, 5.0), (1, 20.0, 8.0), (2, 30.0, 9.0)]:
        persistence.append_fitness_entry(tmp_path, "ant", gen, best, avg)

    history = persistence.load_fitness_history(tmp_path, "ant", before_generation=3)

    assert history == [(10.0, 5.0), (20.0, 8.0), (30.0, 9.0)]


def test_history_excludes_rows_from_a_previous_lineage(tmp_path):
    """After a save reset, the old lineage's rows no longer line up."""
    persistence.append_fitness_entry(tmp_path, "ant", 50, 99.0, 44.0)
    persistence.append_fitness_entry(tmp_path, "ant", 0, 10.0, 5.0)
    persistence.append_fitness_entry(tmp_path, "ant", 1, 20.0, 8.0)

    history = persistence.load_fitness_history(tmp_path, "ant", before_generation=2)

    assert history == [(10.0, 5.0), (20.0, 8.0)]


def test_history_ignores_rows_newer_than_the_save(tmp_path):
    """A torn shutdown can log a generation the save never recorded."""
    persistence.append_fitness_entry(tmp_path, "ant", 0, 10.0, 5.0)
    persistence.append_fitness_entry(tmp_path, "ant", 1, 20.0, 8.0)

    history = persistence.load_fitness_history(tmp_path, "ant", before_generation=1)

    assert history == [(10.0, 5.0)]


def test_history_missing_log_is_empty(tmp_path):
    assert persistence.load_fitness_history(tmp_path, "ant", 5) == []
