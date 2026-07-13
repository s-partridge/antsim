"""Tests for Population initialization and save-slot migration."""

import json

import antsim.config as config
from antsim import persistence
from antsim.organism import ORGANISMS
from antsim.population import Population


def _sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SAVE_ENABLED", True)
    monkeypatch.setattr(config, "FITNESS_LOG_ENABLED", False)
    monkeypatch.setattr(config, "SAVE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "FITNESS_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CREATURE_COUNT", 4)


def test_initialize_writes_the_slot_immediately(monkeypatch, tmp_path):
    """A fresh lineage is resumable before its first generation ends."""
    _sandbox(monkeypatch, tmp_path)

    Population(ORGANISMS["ant"]).initialize()

    assert (tmp_path / "antsim_population_ant.json").exists()


def test_initialize_migrates_a_legacy_slot(monkeypatch, tmp_path):
    """Resuming from the legacy shared file writes the per-organism slot
    at startup instead of waiting for a generation end."""
    _sandbox(monkeypatch, tmp_path)
    ant = ORGANISMS["ant"]
    genomes = [[0.1] * ant.genome_length for _ in range(4)]
    (tmp_path / persistence.LEGACY_SAVE_NAME).write_text(json.dumps({
        "version": 1,
        "organism": "ant",
        "generation": 9,
        "genome_length": ant.genome_length,
        "genomes": genomes,
    }))

    population = Population(ant)
    loaded = population.initialize()

    assert population.generation == 9
    assert loaded == genomes
    migrated = json.loads((tmp_path / "antsim_population_ant.json").read_text())
    assert migrated["generation"] == 9
    assert migrated["genomes"] == genomes


def test_initialize_respects_save_disabled(monkeypatch, tmp_path):
    _sandbox(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "SAVE_ENABLED", False)

    Population(ORGANISMS["ant"]).initialize()

    assert not (tmp_path / "antsim_population_ant.json").exists()
