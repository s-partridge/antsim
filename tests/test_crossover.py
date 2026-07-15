"""Tests for crossover strategies and genome segment maps."""

import random
from types import SimpleNamespace

import pytest

from antsim.brain import MLPSpec, RNNSpec, SetRNNSpec
from antsim.crossover import (
    ModularCrossover,
    SBXCrossover,
    UniformCrossover,
    population_segments,
)

FLAT_SENSES = SimpleNamespace(input_count=5)
ENTITY_SENSES = SimpleNamespace(tuple_width=4, extras_count=3)
OUTPUTS = 2


def _transitions(values):
    """Count value changes along a sequence — a single-point split has 1."""
    return sum(1 for prev, cur in zip(values, values[1:]) if prev != cur)


# --- uniform ---------------------------------------------------------


def test_uniform_takes_every_gene_from_a_parent():
    random.seed(2)
    child = UniformCrossover().cross([1.0] * 40, [2.0] * 40, segments=[])
    assert len(child) == 40
    assert all(gene in (1.0, 2.0) for gene in child)
    assert 1.0 in child and 2.0 in child  # 2^-40 odds of a false failure


# --- sbx -------------------------------------------------------------


def test_sbx_pair_preserves_the_parents_sum():
    """Blending moves children around the midpoint, never off it."""
    random.seed(5)
    sbx = SBXCrossover(eta=2.0)
    for _ in range(200):
        ga, gb = random.uniform(-2, 2), random.uniform(-2, 2)
        c1, c2 = sbx.blend_pair(ga, gb)
        assert c1 + c2 == pytest.approx(ga + gb, abs=1e-12)


def test_sbx_high_eta_hugs_the_parents():
    random.seed(5)
    sbx = SBXCrossover(eta=1e6)
    c1, c2 = sbx.blend_pair(-0.5, 0.75)
    assert c1 == pytest.approx(-0.5, abs=1e-3)
    assert c2 == pytest.approx(0.75, abs=1e-3)


def test_sbx_child_matches_parent_length():
    random.seed(5)
    child = SBXCrossover().cross([0.1] * 30, [0.9] * 30, segments=[])
    assert len(child) == 30


# --- modular ---------------------------------------------------------


def test_modular_splits_once_within_each_module():
    random.seed(9)
    segments = [("a", list(range(0, 6))), ("b", list(range(6, 12)))]
    strategy = ModularCrossover(whole_module_rate=0.0, genome_split_rate=0.0)

    for _ in range(20):
        child = strategy.cross([0.0] * 12, [1.0] * 12, segments)
        for _name, indices in segments:
            values = [child[i] for i in indices]
            # Exactly one switch, and both parents contribute: the
            # split point lies strictly inside the segment.
            assert _transitions(values) == 1


def test_modular_whole_module_rate_copies_modules_intact():
    random.seed(9)
    segments = [("a", list(range(0, 6))), ("b", list(range(6, 12)))]
    strategy = ModularCrossover(whole_module_rate=1.0, genome_split_rate=0.0)

    child = strategy.cross([0.0] * 12, [1.0] * 12, segments)
    for _name, indices in segments:
        values = {child[i] for i in indices}
        assert values == {0.0} or values == {1.0}


def test_modular_genome_split_rate_ignores_module_boundaries():
    random.seed(9)
    segments = [("a", list(range(0, 6))), ("b", list(range(6, 12)))]
    strategy = ModularCrossover(whole_module_rate=0.0, genome_split_rate=1.0)

    child = strategy.cross([0.0] * 12, [1.0] * 12, segments)
    assert _transitions(child) == 1


def test_modular_respects_strided_segments():
    """Splits happen in segment order, not flat genome order."""
    random.seed(9)
    even = list(range(0, 12, 2))
    odd = list(range(1, 12, 2))
    strategy = ModularCrossover(whole_module_rate=0.0, genome_split_rate=0.0)

    a = [float(i) for i in range(12)]
    b = [float(i + 100) for i in range(12)]
    child = strategy.cross(a, b, [("even", even), ("odd", odd)])

    # Every gene comes from the matching position of a parent...
    assert all(child[i] in (a[i], b[i]) for i in range(12))
    # ...and each segment switches parent exactly once, in its order.
    for indices in (even, odd):
        source = [0 if child[i] == a[i] else 1 for i in indices]
        assert _transitions(source) == 1


def test_modular_single_gene_segment_copies_whole():
    random.seed(9)
    strategy = ModularCrossover(whole_module_rate=0.0, genome_split_rate=0.0)
    child = strategy.cross([0.0, 0.0], [1.0, 1.0], [("sigma", [0]), ("rest", [1])])
    assert child[0] in (0.0, 1.0)


# --- segment maps ----------------------------------------------------


def _assert_partition(segments, genome_length):
    """Segments must tile the genome exactly: no gaps, no overlaps."""
    combined = sorted(i for _name, indices in segments for i in indices)
    assert combined == list(range(genome_length))


def test_mlp_segments_are_one_per_layer():
    spec = MLPSpec(hidden=(8, 4))
    segments = spec.genome_segments(FLAT_SENSES, OUTPUTS)
    assert [name for name, _ in segments] == ["layer1", "layer2", "layer3"]
    _assert_partition(segments, spec.genome_length(FLAT_SENSES, OUTPUTS))


def test_rnn_segments_split_feedforward_from_recurrent():
    """Hand-checked layout for RNN(2, 2, 1) — 13 genes."""
    spec = RNNSpec(hidden=2)
    senses = SimpleNamespace(input_count=2)
    segments = dict(spec.genome_segments(senses, 1))

    # Per neuron: 2 input weights, 2 recurrent weights, 1 bias.
    assert segments["input_weights"] == [0, 1, 5, 6]
    assert segments["recurrent_weights"] == [2, 3, 7, 8]
    assert segments["hidden_biases"] == [4, 9]
    assert segments["output_layer"] == [10, 11, 12]
    _assert_partition(
        spec.genome_segments(senses, 1), spec.genome_length(senses, 1)
    )


def test_set_segments_lead_with_the_encoder():
    spec = SetRNNSpec(encoder_out=4, hidden=8)
    segments = spec.genome_segments(ENTITY_SENSES, OUTPUTS)

    names = [name for name, _ in segments]
    assert names[0] == "encoder"
    assert all(name.startswith("core.") for name in names[1:])
    assert segments[0][1] == list(range(20))  # (4 wide + bias) x 4 lanes
    _assert_partition(segments, spec.genome_length(ENTITY_SENSES, OUTPUTS))


def test_population_segments_prepend_mutation_genes():
    brain = [("encoder", [0, 1]), ("core.layer1", [2, 3])]
    full = population_segments(brain, extra_gene_count=1)
    assert full == [
        ("mutation", [0]),
        ("encoder", [1, 2]),
        ("core.layer1", [3, 4]),
    ]


def test_population_segments_without_extra_genes_pass_through():
    brain = [("layer1", [0, 1, 2])]
    assert population_segments(brain, extra_gene_count=0) == brain
