"""Tests for antsim population persistence."""

from antsim import persistence
from antsim.brain import genome_length
from antsim.evolution import random_genome


def test_round_trip(tmp_path):
    """Saved populations load back exactly, including the generation number."""
    path = tmp_path / "pop.json"
    genomes = [random_genome(genome_length()) for _ in range(5)]

    persistence.save_population(path, 7, genomes, best_fitness=312.0, avg_fitness=88.5)
    loaded = persistence.load_population(path, genome_length())

    assert loaded is not None
    generation, loaded_genomes = loaded
    assert generation == 7
    assert loaded_genomes == genomes


def test_missing_file_returns_none(tmp_path):
    assert persistence.load_population(tmp_path / "nope.json", genome_length()) is None


def test_topology_mismatch_returns_none(tmp_path):
    """A save from a different brain topology is rejected, not loaded."""
    path = tmp_path / "pop.json"
    genomes = [random_genome(10) for _ in range(3)]

    persistence.save_population(path, 2, genomes, best_fitness=1.0, avg_fitness=1.0)

    assert persistence.load_population(path, genome_length()) is None


def test_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "pop.json"
    path.write_text("{not valid json")

    assert persistence.load_population(path, genome_length()) is None
