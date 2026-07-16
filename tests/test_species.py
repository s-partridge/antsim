"""Tests for the species INI loader."""

from types import SimpleNamespace

import pytest

from antsim.brain import MLPBrain, RNNBrain
from antsim.crossover import ModularCrossover, UniformCrossover
from antsim.motors import MomentumDrive
from antsim.mutation import (
    AnnealedMutation,
    SelfAdaptiveMutation,
    StaticMutation,
)
from antsim.senses import EntityVision, WhiskerSenses
from antsim.species import load_species

MINIMAL = """
[ant]
senses = food_compass
senses.vision_range = 400
motors = direct_drive
motors.max_speed = 140
motors.turn_rate = 4.0
brain = mlp
brain.hidden = 6
"""


def _load(tmp_path, text):
    path = tmp_path / "species.ini"
    path.write_text(text, encoding="utf-8")
    return load_species(path)


def test_shipped_file_defines_the_known_species():
    registry = load_species()
    assert set(registry) == {
        "ant", "beetle", "wasp", "mantis", "dragonfly", "lacewing",
        "orbweaver", "termite", "stagbeetle", "hornet",
    }
    # Genome-format guards: existing save files depend on these.
    assert registry["ant"].genome_length == 50
    assert registry["dragonfly"].genome_length == 82


def test_stagbeetle_wires_the_whole_stack_together():
    """Entity vision + proprioception + recurrent core + sigma gene."""
    stagbeetle = load_species()["stagbeetle"]

    assert isinstance(stagbeetle.senses, EntityVision)
    assert stagbeetle.senses.extras_count == 4  # speed channel is on
    assert isinstance(stagbeetle.motors, MomentumDrive)
    assert isinstance(stagbeetle.mutation(), SelfAdaptiveMutation)

    # 20 encoder genes + an RNN core over (4 lanes + 4 extras).
    expected = 20 + RNNBrain.genome_length(8, 8, 2)
    assert stagbeetle.genome_length == expected == 174

    # The sigma gene the strategy prepends is the population's business.
    population_genome = (
        stagbeetle.genome_length + stagbeetle.mutation().extra_gene_count
    )
    assert population_genome == 175


def test_lacewing_wires_the_whisker_convolution():
    from antsim.brain import ConvBrainSpec, MLPBrain

    lacewing = load_species()["lacewing"]
    assert isinstance(lacewing.senses, EntityVision)
    assert isinstance(lacewing.brain, ConvBrainSpec)

    # 4 filters x (3x2 + bias) kernel genes, MLP core over the 8x4
    # feature map plus 3 extras.
    expected = 28 + MLPBrain.genome_length((35, 6, 2))
    assert lacewing.genome_length == expected == 258


def test_orbweaver_wires_attention_pooling():
    from antsim.brain import AttnBrainSpec, MLPBrain

    orbweaver = load_species()["orbweaver"]
    assert isinstance(orbweaver.senses, EntityVision)
    assert isinstance(orbweaver.brain, AttnBrainSpec)

    # 16 query + 20 key + 20 value + 8 null genes; MLP core over the
    # 4x4 pool plus 3 extras.
    expected = 64 + MLPBrain.genome_length((19, 6, 2))
    assert orbweaver.genome_length == expected == 198


def test_termite_is_an_orbweaver_selected_for_company():
    from antsim.fitness import Grouping

    registry = load_species()
    termite, orbweaver = registry["termite"], registry["orbweaver"]

    assert isinstance(termite.fitness, Grouping)
    # Same body and brain: the lineages differ only in what selection
    # rewards, so their genome formats match.
    assert termite.genome_length == orbweaver.genome_length == 198


def test_minimal_section_loads_with_static_default(tmp_path):
    species = _load(tmp_path, MINIMAL)["ant"]
    assert species.name == "ant"
    assert species.genome_length == 50
    assert species.mutation is StaticMutation


def test_hidden_layers_parse_as_a_tuple(tmp_path):
    text = MINIMAL.replace("brain.hidden = 6", "brain.hidden = 8,4")
    species = _load(tmp_path, text)["ant"]
    assert species.genome_length == MLPBrain.genome_length((5, 8, 4, 2))


def test_mutation_params_bake_into_the_factory(tmp_path):
    text = MINIMAL + "mutation = annealed\nmutation.window = 5\n"
    species = _load(tmp_path, text)["ant"]

    strategy = species.mutation()
    assert isinstance(strategy, AnnealedMutation)
    # A 5-generation stall triggers the burst only if window=5 took.
    history = [(300.0, 100.0)] + [(250.0, 100.0)] * 5
    strategy.observe_generation(history)
    assert strategy.sigma_factor == 3.0


def test_crossover_defaults_to_uniform(tmp_path):
    species = _load(tmp_path, MINIMAL)["ant"]
    assert isinstance(species.crossover, UniformCrossover)


def test_fitness_defaults_to_food_total(tmp_path):
    from antsim.fitness import FoodTotal

    species = _load(tmp_path, MINIMAL)["ant"]
    assert isinstance(species.fitness, FoodTotal)


def test_fitness_axis_parses_with_parameters(tmp_path):
    from antsim.fitness import FoodRate

    text = MINIMAL + "fitness = food_rate\nfitness.food_weight = 50\n"
    species = _load(tmp_path, text)["ant"]
    assert isinstance(species.fitness, FoodRate)
    creature = SimpleNamespace(food_eaten=4.0)
    assert species.fitness.score(creature, 20.0) == 10.0


def test_crossover_axis_parses_with_parameters(tmp_path):
    text = MINIMAL + "crossover = modular\ncrossover.whole_module_rate = 0.5\n"
    species = _load(tmp_path, text)["ant"]
    assert isinstance(species.crossover, ModularCrossover)


def test_unknown_axis_type_is_rejected(tmp_path):
    text = MINIMAL.replace("senses = food_compass", "senses = telepathy")
    with pytest.raises(ValueError, match="unknown senses type 'telepathy'"):
        _load(tmp_path, text)


def test_unknown_parameter_is_rejected(tmp_path):
    text = MINIMAL + "motors.top_speed = 900\n"
    with pytest.raises(ValueError, match="unknown parameter motors.top_speed"):
        _load(tmp_path, text)


def test_stray_key_is_rejected(tmp_path):
    text = MINIMAL + "sensse.vision_range = 400\n"
    with pytest.raises(ValueError, match="unknown key"):
        _load(tmp_path, text)


def test_missing_required_axis_is_rejected(tmp_path):
    text = MINIMAL.replace("brain = mlp\n", "").replace("brain.hidden = 6\n", "")
    with pytest.raises(ValueError, match="missing required key 'brain'"):
        _load(tmp_path, text)


def test_missing_required_parameter_is_rejected(tmp_path):
    text = MINIMAL.replace("senses.vision_range = 400\n", "")
    with pytest.raises(ValueError, match="vision_range"):
        _load(tmp_path, text)


def test_unparseable_value_is_rejected(tmp_path):
    text = MINIMAL.replace("motors.max_speed = 140", "motors.max_speed = fast")
    with pytest.raises(ValueError, match="cannot parse 'fast'"):
        _load(tmp_path, text)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_species(tmp_path / "nope.ini")


def test_default_section_is_inherited(tmp_path):
    text = "[DEFAULT]\nmutation = annealed\nmutation.window = 5\n" + MINIMAL

    strategy = _load(tmp_path, text)["ant"].mutation()

    assert isinstance(strategy, AnnealedMutation)
    history = [(300.0, 100.0)] + [(250.0, 100.0)] * 5
    strategy.observe_generation(history)
    assert strategy.sigma_factor == 3.0  # window=5 was inherited


def test_section_keys_override_defaults(tmp_path):
    text = (
        "[DEFAULT]\nmutation = annealed\n"
        + MINIMAL
        + "mutation = static\n"
    )
    species = _load(tmp_path, text)["ant"]
    assert species.mutation is StaticMutation


def test_inapplicable_default_param_is_skipped(tmp_path):
    """A default the chosen type doesn't take must not poison the species."""
    text = (
        "[DEFAULT]\nmutation.window = 15\n"  # annealed-only parameter
        + MINIMAL
        + "mutation = static\n"
    )
    species = _load(tmp_path, text)["ant"]
    assert isinstance(species.mutation(), StaticMutation)


def test_sigma_default_applies_to_every_strategy(tmp_path):
    """sigma is one knob everywhere; self_adaptive seeds its gene with it."""
    text = (
        "[DEFAULT]\nmutation.sigma = 0.3\n"
        + MINIMAL
        + "mutation = self_adaptive\n"
    )
    strategy = _load(tmp_path, text)["ant"].mutation()
    assert isinstance(strategy, SelfAdaptiveMutation)
    assert strategy.random_genome(10)[0] == 0.3  # seeded sigma gene


def test_own_key_is_still_strict_even_if_type_changes(tmp_path):
    """Leniency covers inherited keys only, never a section's own."""
    text = MINIMAL + "mutation = static\nmutation.window = 15\n"
    with pytest.raises(ValueError, match="unknown parameter mutation.window"):
        _load(tmp_path, text)


def test_default_param_fitting_no_type_is_rejected(tmp_path):
    text = "[DEFAULT]\nmutation.sgima = 0.4\n" + MINIMAL
    with pytest.raises(ValueError, match=r"\[DEFAULT\].*fits no mutation type"):
        _load(tmp_path, text)


def test_default_unknown_axis_is_rejected(tmp_path):
    text = "[DEFAULT]\nbody.mass = 10\n" + MINIMAL
    with pytest.raises(ValueError, match=r"\[DEFAULT\] unknown key"):
        _load(tmp_path, text)


def test_int_parameters_convert(tmp_path):
    text = MINIMAL.replace(
        "senses = food_compass\nsenses.vision_range = 400",
        "senses = whiskers\nsenses.sector_count = 5\n"
        "senses.fov_degrees = 240\nsenses.vision_range = 300",
    )
    species = _load(tmp_path, text)["ant"]
    assert isinstance(species.senses, WhiskerSenses)
    assert species.senses.input_count == 8
