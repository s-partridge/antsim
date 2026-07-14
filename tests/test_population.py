"""Tests for Population initialization and save-slot migration."""

import json
from dataclasses import replace

from antsim import persistence
from antsim.mutation import SelfAdaptiveMutation
from antsim.persistence import LineageStore
from antsim.population import Population
from antsim.species import load_species

SPECIES = load_species()


def _population(tmp_path, species=None, save_enabled=True):
    """A small population persisting into tmp_path (fitness log off)."""
    store = LineageStore(
        tmp_path, tmp_path, save_enabled=save_enabled, log_enabled=False
    )
    return Population(
        species if species is not None else SPECIES["ant"],
        store,
        size=4,
        trials_per_generation=1,
        elite_count=2,
        tournament_k=3,
    )


def _self_adaptive_ant():
    """The ant species rebuilt to breed with the self-adaptive strategy."""
    return replace(SPECIES["ant"], mutation=SelfAdaptiveMutation)


def test_initialize_writes_the_slot_immediately(tmp_path):
    """A fresh lineage is resumable before its first generation ends."""
    _population(tmp_path).initialize()

    assert (tmp_path / "antsim_population_ant.json").exists()


def test_initialize_migrates_a_legacy_slot(tmp_path):
    """Resuming from the legacy shared file writes the per-species slot
    at startup instead of waiting for a generation end."""
    ant = SPECIES["ant"]
    genomes = [[0.1] * ant.genome_length for _ in range(4)]
    (tmp_path / persistence.LEGACY_SAVE_NAME).write_text(json.dumps({
        "version": 1,
        "organism": "ant",
        "generation": 9,
        "genome_length": ant.genome_length,
        "genomes": genomes,
    }))

    population = _population(tmp_path)
    loaded = population.initialize()

    assert population.generation == 9
    assert loaded == genomes
    migrated = json.loads((tmp_path / "antsim_population_ant.json").read_text())
    assert migrated["generation"] == 9
    assert migrated["genomes"] == genomes


def test_initialize_respects_save_disabled(tmp_path):
    _population(tmp_path, save_enabled=False).initialize()

    assert not (tmp_path / "antsim_population_ant.json").exists()


def test_gene_carrying_strategy_extends_genome_and_hides_it_from_brains(tmp_path):
    """Self-adaptive genomes are one gene longer; brains see their slice."""
    ant = _self_adaptive_ant()
    population = _population(tmp_path, species=ant)

    genomes = population.initialize()

    assert population.genome_length == ant.genome_length + 1
    assert all(len(genome) == ant.genome_length + 1 for genome in genomes)
    # build_brain strips the sigma gene — constructing succeeds even
    # though the full genome is too long for the brain topology.
    brain = population.build_brain(genomes[0])
    outputs = brain.forward([0.5] * ant.senses.input_count)
    assert len(outputs) == ant.motors.output_count


def test_strategy_change_invalidates_old_save(tmp_path):
    """A static-era save (50 genes) is ignored under self-adaptive (51)."""
    _population(tmp_path).initialize()  # writes a 50-gene save

    population = _population(tmp_path, species=_self_adaptive_ant())
    population.initialize()

    assert population.generation == 0  # fresh start, not resumed
