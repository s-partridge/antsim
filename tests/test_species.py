"""Tests for the species INI loader."""

import pytest

from antsim.brain import MLPBrain
from antsim.mutation import AnnealedMutation, StaticMutation
from antsim.senses import WhiskerSenses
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
    assert set(registry) == {"ant", "beetle", "wasp", "mantis", "dragonfly"}
    # Genome-format guards: existing save files depend on these.
    assert registry["ant"].genome_length == 50
    assert registry["dragonfly"].genome_length == 82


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


def test_int_parameters_convert(tmp_path):
    text = MINIMAL.replace(
        "senses = food_compass\nsenses.vision_range = 400",
        "senses = whiskers\nsenses.sector_count = 5\n"
        "senses.fov_degrees = 240\nsenses.vision_range = 300",
    )
    species = _load(tmp_path, text)["ant"]
    assert isinstance(species.senses, WhiskerSenses)
    assert species.senses.input_count == 8
