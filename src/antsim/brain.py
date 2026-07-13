"""
Brains: genome-driven neural networks.

A Brain maps sensor inputs to raw output activations; the organism's
motor model interprets those outputs as movement. Brains are built from
flat float genomes so the genetic algorithm never needs to know network
structure — crossover and mutation operate on plain lists.

Topology is no longer fixed here: layer sizes come from the organism
definition (input count from its senses, output count from its motors,
hidden layers from the organism itself).

Classes:
    Brain: ABC for genome-driven brains
    MLPBrain: Feedforward tanh MLP (a recurrent variant can subclass
              Brain later without touching the GA or the world)
"""

import math
from abc import ABC, abstractmethod


class Brain(ABC):
    """
    Abstract base class for genome-driven brains.

    One instance belongs to one creature for one lifetime. Stateful
    implementations (e.g. recurrent networks) keep their hidden state
    on the instance; a fresh brain is built at every spawn, so state
    never leaks between generations.
    """

    @abstractmethod
    def forward(self, inputs: list[float]) -> list[float]:
        """
        Map sensor inputs to output activations.

        :param inputs: Sensor values from the organism's senses
        :type inputs: list[float]
        :returns: Output activations in -1..1, one per motor output
        :rtype: list[float]
        """


class MLPBrain(Brain):
    """
    Feedforward MLP with tanh activations throughout.

    The genome is consumed neuron-by-neuron: for each output neuron in
    each layer, n_in weights followed by one bias.
    """

    def __init__(self, layer_sizes: tuple[int, ...], genome: list[float]) -> None:
        """
        Build the network from a genome.

        :param layer_sizes: Neuron counts per layer, inputs first
        :type layer_sizes: tuple[int, ...]
        :param genome: Flat float list, length genome_length(layer_sizes)
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        expected = MLPBrain.genome_length(layer_sizes)
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != required {expected} "
                f"for layers {layer_sizes}"
            )

        # Each layer is a list of (weights, bias) tuples, one per neuron.
        self._layers: list[list[tuple[list[float], float]]] = []
        idx = 0
        for n_in, n_out in zip(layer_sizes, layer_sizes[1:]):
            neurons = []
            for _ in range(n_out):
                weights = genome[idx:idx + n_in]
                idx += n_in
                bias = genome[idx]
                idx += 1
                neurons.append((weights, bias))
            self._layers.append(neurons)

    @staticmethod
    def genome_length(layer_sizes: tuple[int, ...]) -> int:
        """
        Compute the genome size a topology requires.

        Each layer transition needs (n_in + 1) * n_out floats — weights
        plus one bias per output neuron.

        :param layer_sizes: Neuron counts per layer, inputs first
        :type layer_sizes: tuple[int, ...]
        :returns: Total number of floats in a valid genome
        :rtype: int
        """
        total = 0
        for n_in, n_out in zip(layer_sizes, layer_sizes[1:]):
            total += (n_in + 1) * n_out
        return total

    def forward(self, inputs: list[float]) -> list[float]:
        activations = inputs
        for layer in self._layers:
            activations = [
                math.tanh(
                    sum(w * x for w, x in zip(weights, activations)) + bias
                )
                for weights, bias in layer
            ]
        return activations
