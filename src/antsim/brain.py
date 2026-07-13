"""
Tiny feedforward neural network driven by a flat float genome.

The Brain is a fixed-topology MLP whose weights and biases are read
directly from a genome (a flat list of floats). This makes the genetic
algorithm trivial: genomes are just float lists, and crossover/mutation
never need to know the network's structure.

Topology (LAYER_SIZES):
    5 inputs  -> 6 hidden (tanh) -> 2 outputs (tanh)

Inputs (in order):
    sin(angle to nearest food, relative to heading)
    cos(angle to nearest food, relative to heading)
    distance to nearest food, normalized to [0, 1] by VISION_RANGE
    own energy, normalized to [0, 1] by ENERGY_MAX
    constant bias input (1.0)

Outputs (in order):
    turn:   -1..1, scaled by TURN_RATE
    thrust:  0..1 (tanh output remapped), scaled by MAX_SPEED

Classes:
    Brain: Fixed-topology MLP built from a genome

Functions:
    genome_length: Number of floats a genome must contain
"""

import math

# (inputs, hidden, outputs) — changing this changes genome_length(),
# which invalidates any previously evolved genomes.
LAYER_SIZES = (5, 6, 2)


def genome_length() -> int:
    """
    Compute the genome size required by the network topology.

    Each layer transition needs (n_in + 1) * n_out floats — weights
    plus one bias per output neuron.

    :returns: Total number of floats in a valid genome
    :rtype: int
    """
    total = 0
    for n_in, n_out in zip(LAYER_SIZES, LAYER_SIZES[1:]):
        total += (n_in + 1) * n_out
    return total


class Brain:
    """
    Fixed-topology MLP whose parameters come from a flat genome.

    The genome is consumed neuron-by-neuron: for each output neuron in
    each layer, n_in weights followed by one bias. All neurons use tanh
    activation.
    """

    def __init__(self, genome: list[float]) -> None:
        """
        Build the network from a genome.

        :param genome: Flat list of floats, length genome_length()
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        if len(genome) != genome_length():
            raise ValueError(
                f"Genome length {len(genome)} != required {genome_length()}"
            )

        # Each layer is a list of (weights, bias) tuples, one per neuron.
        self._layers: list[list[tuple[list[float], float]]] = []
        idx = 0
        for n_in, n_out in zip(LAYER_SIZES, LAYER_SIZES[1:]):
            neurons = []
            for _ in range(n_out):
                weights = genome[idx:idx + n_in]
                idx += n_in
                bias = genome[idx]
                idx += 1
                neurons.append((weights, bias))
            self._layers.append(neurons)

    def forward(self, inputs: list[float]) -> tuple[float, float]:
        """
        Run the network and produce movement commands.

        :param inputs: Sensor values, length LAYER_SIZES[0]
        :type inputs: list[float]
        :returns: (turn, thrust) — turn in -1..1, thrust in 0..1
        :rtype: tuple[float, float]
        """
        activations = inputs
        for layer in self._layers:
            activations = [
                math.tanh(
                    sum(w * x for w, x in zip(weights, activations)) + bias
                )
                for weights, bias in layer
            ]

        turn = activations[0]
        thrust = (activations[1] + 1.0) / 2.0
        return turn, thrust
