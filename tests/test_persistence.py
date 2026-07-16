"""Tests for antsim population persistence and the fitness log."""

from antsim import persistence
from antsim.evolution import random_genome

GENOME_LENGTH = 50


def _save(save_dir, genomes, species="ant", generation=7):
    persistence.save_population(
        save_dir, species, generation, genomes, best_fitness=312.0, avg_fitness=88.5
    )


def test_round_trip(tmp_path):
    """Saved populations load back exactly, including the generation number."""
    import json

    genomes = [random_genome(GENOME_LENGTH) for _ in range(5)]

    _save(tmp_path, genomes)
    loaded = persistence.load_population(tmp_path, GENOME_LENGTH, "ant")

    assert (tmp_path / "antsim_population_ant.json").exists()
    assert loaded is not None
    generation, loaded_genomes = loaded
    assert generation == 7
    assert loaded_genomes == genomes
    # New saves are tagged under the current key, not the pre-rename one.
    payload = json.loads((tmp_path / "antsim_population_ant.json").read_text())
    assert payload[persistence.SPECIES_KEY] == "ant"
    assert persistence.LEGACY_SPECIES_KEY not in payload


def test_missing_file_returns_none(tmp_path):
    assert persistence.load_population(tmp_path, GENOME_LENGTH, "ant") is None


def test_save_slots_are_per_species(tmp_path):
    """Each species' lineage lives in its own slot; no cross-loading."""
    _save(tmp_path, [random_genome(GENOME_LENGTH) for _ in range(3)], species="beetle")

    assert persistence.load_population(tmp_path, GENOME_LENGTH, "ant") is None
    assert persistence.load_population(tmp_path, GENOME_LENGTH, "beetle") is not None


def test_legacy_shared_slot_loads_as_fallback(tmp_path):
    """Old saves in the shared slot (untagged, embedded history) still load."""
    import json

    genomes = [random_genome(GENOME_LENGTH) for _ in range(3)]
    (tmp_path / persistence.LEGACY_SAVE_NAME).write_text(json.dumps({
        "version": 1,
        "generation": 4,
        "genome_length": GENOME_LENGTH,
        "history": [[10.0, 5.0]],
        "genomes": genomes,
    }))

    loaded = persistence.load_population(tmp_path, GENOME_LENGTH, "ant")

    assert loaded is not None
    assert loaded[0] == 4


def test_legacy_fallback_still_checks_species_tag(tmp_path):
    """A legacy save tagged with another species (old key) is rejected."""
    import json

    (tmp_path / persistence.LEGACY_SAVE_NAME).write_text(json.dumps({
        "version": 1,
        "organism": "beetle",
        "generation": 4,
        "genome_length": GENOME_LENGTH,
        "genomes": [random_genome(GENOME_LENGTH) for _ in range(3)],
    }))

    assert persistence.load_population(tmp_path, GENOME_LENGTH, "ant") is None


def test_save_tagged_under_the_pre_rename_key_loads(tmp_path):
    """A slot written before the Organism -> Species rename still resumes."""
    import json

    genomes = [random_genome(GENOME_LENGTH) for _ in range(3)]
    (tmp_path / "antsim_population_ant.json").write_text(json.dumps({
        "version": 1,
        "organism": "ant",
        "generation": 12,
        "genome_length": GENOME_LENGTH,
        "genomes": genomes,
    }))

    loaded = persistence.load_population(tmp_path, GENOME_LENGTH, "ant")

    assert loaded is not None
    assert loaded == (12, genomes)


def test_topology_mismatch_returns_none(tmp_path):
    """A save with a different genome length is rejected, not loaded."""
    _save(tmp_path, [random_genome(10) for _ in range(3)])

    assert persistence.load_population(tmp_path, GENOME_LENGTH, "ant") is None


def test_corrupt_file_returns_none(tmp_path):
    (tmp_path / "antsim_population_ant.json").write_text("{not valid json")

    assert persistence.load_population(tmp_path, GENOME_LENGTH, "ant") is None


def test_fitness_log_appends_with_single_header(tmp_path):
    """The CSV log gets one header row, then appends a row per generation."""
    persistence.append_fitness_entry(tmp_path, "ant", 5, 120.0, 33.25, 0.05)
    persistence.append_fitness_entry(tmp_path, "ant", 6, 150.5, 40.0, 0.075)

    lines = (tmp_path / "fitness_ant.csv").read_text().splitlines()
    assert lines == [
        "generation,best,avg,pellets_avg",
        "5,120.0000,33.2500,0.050000",
        "6,150.5000,40.0000,0.075000",
    ]


def test_history_reads_rows_from_before_the_pellets_column(tmp_path):
    """Logs from the three-column era still rebuild the graph."""
    path = tmp_path / "fitness_ant.csv"
    path.write_text(
        "generation,best,avg\n"
        "0,10.0000,5.0000\n"      # pre-column row
        "1,20.0000,8.0000\n",     # pre-column row
        encoding="utf-8",
    )
    persistence.append_fitness_entry(tmp_path, "ant", 2, 30.0, 9.0, 0.1)

    history = persistence.load_fitness_history(tmp_path, "ant", before_generation=3)

    assert history == [(10.0, 5.0), (20.0, 8.0), (30.0, 9.0)]


def test_fitness_log_is_per_species(tmp_path):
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
