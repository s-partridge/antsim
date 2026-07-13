"""
Brains: genome-driven neural networks.

A Brain maps sensor inputs to raw output activations; the organism's
motor model interprets those outputs as movement. Brains are built from
flat float genomes so the genetic algorithm never needs to know network
structure — crossover and mutation operate on plain lists.

Topology is no longer fixed here: layer sizes come from the organism
definition (input count from its senses, output count from its motors,
hidden layers from the organism itself).

Because evolution is the only trainer, recurrence costs nothing extra:
there is no backpropagation through time, so recurrent weights are
just more genes in the flat genome.

Classes:
    Brain: ABC for genome-driven brains
    MLPBrain: Feedforward tanh MLP
    RNNBrain: Elman-style recurrent network with per-lifetime state
    BrainSpec: ABC describing a brain architecture for an Organism
    MLPSpec: BrainSpec for MLPBrain
    RNNSpec: BrainSpec for RNNBrain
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


class RNNBrain(Brain):
    """
    Elman-style recurrent network: one hidden layer whose activations
    feed back into itself on the next tick.

        h_t = tanh(W_in · x_t + W_rec · h_{t-1} + b)
        y_t = tanh(W_out · h_t + b_out)

    The hidden state is per-instance and starts at zeros, so memory
    lasts exactly one creature lifetime (a fresh brain is built at
    every spawn).

    Genome layout: for each hidden neuron, input_count input weights,
    then hidden_count recurrent weights, then one bias; followed by a
    standard (hidden_count + 1) * output_count output layer.
    """

    def __init__(
        self,
        input_count: int,
        hidden_count: int,
        output_count: int,
        genome: list[float],
    ) -> None:
        """
        Build the network from a genome.

        :param input_count: Number of sensor inputs
        :type input_count: int
        :param hidden_count: Number of recurrent hidden neurons
        :type hidden_count: int
        :param output_count: Number of outputs
        :type output_count: int
        :param genome: Flat float list, length genome_length(...)
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        expected = RNNBrain.genome_length(input_count, hidden_count, output_count)
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != required {expected} for "
                f"RNN({input_count}, {hidden_count}, {output_count})"
            )

        idx = 0
        # (input weights, recurrent weights, bias) per hidden neuron.
        self._hidden_neurons: list[tuple[list[float], list[float], float]] = []
        for _ in range(hidden_count):
            in_weights = genome[idx:idx + input_count]
            idx += input_count
            rec_weights = genome[idx:idx + hidden_count]
            idx += hidden_count
            bias = genome[idx]
            idx += 1
            self._hidden_neurons.append((in_weights, rec_weights, bias))

        self._output_neurons: list[tuple[list[float], float]] = []
        for _ in range(output_count):
            weights = genome[idx:idx + hidden_count]
            idx += hidden_count
            bias = genome[idx]
            idx += 1
            self._output_neurons.append((weights, bias))

        self._state: list[float] = [0.0] * hidden_count

    @staticmethod
    def genome_length(input_count: int, hidden_count: int, output_count: int) -> int:
        """
        Compute the genome size an RNN topology requires.

        :param input_count: Number of sensor inputs
        :type input_count: int
        :param hidden_count: Number of recurrent hidden neurons
        :type hidden_count: int
        :param output_count: Number of outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """
        hidden = (input_count + hidden_count + 1) * hidden_count
        output = (hidden_count + 1) * output_count
        return hidden + output

    def forward(self, inputs: list[float]) -> list[float]:
        new_state = [
            math.tanh(
                sum(w * x for w, x in zip(in_weights, inputs))
                + sum(w * h for w, h in zip(rec_weights, self._state))
                + bias
            )
            for in_weights, rec_weights, bias in self._hidden_neurons
        ]
        self._state = new_state

        return [
            math.tanh(sum(w * h for w, h in zip(weights, new_state)) + bias)
            for weights, bias in self._output_neurons
        ]


class BrainSpec(ABC):
    """
    Architecture description an Organism carries instead of a live brain.

    Brains are stateful and per-creature, so organisms hold a spec that
    can size genomes and stamp out fresh brain instances at spawn time.
    Input and output counts come from the organism's senses and motors.
    """

    @abstractmethod
    def genome_length(self, input_count: int, output_count: int) -> int:
        """
        Genome size this architecture needs for given I/O counts.

        :param input_count: Number of sensor inputs
        :type input_count: int
        :param output_count: Number of motor outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """

    @abstractmethod
    def build(
        self, input_count: int, output_count: int, genome: list[float]
    ) -> Brain:
        """
        Construct a fresh brain instance from a genome.

        :param input_count: Number of sensor inputs
        :type input_count: int
        :param output_count: Number of motor outputs
        :type output_count: int
        :param genome: Flat float genome
        :type genome: list[float]
        :returns: A new brain for one creature lifetime
        :rtype: Brain
        """


class MLPSpec(BrainSpec):
    """BrainSpec for a feedforward MLP with the given hidden layers."""

    def __init__(self, hidden: tuple[int, ...]) -> None:
        """
        :param hidden: Hidden layer sizes, e.g. (6,) or (8, 4)
        :type hidden: tuple[int, ...]
        """
        self._hidden = hidden

    def _layer_sizes(self, input_count: int, output_count: int) -> tuple[int, ...]:
        return (input_count, *self._hidden, output_count)

    def genome_length(self, input_count: int, output_count: int) -> int:
        return MLPBrain.genome_length(self._layer_sizes(input_count, output_count))

    def build(
        self, input_count: int, output_count: int, genome: list[float]
    ) -> Brain:
        return MLPBrain(self._layer_sizes(input_count, output_count), genome)


class RNNSpec(BrainSpec):
    """BrainSpec for an Elman RNN with the given hidden neuron count."""

    def __init__(self, hidden: int) -> None:
        """
        :param hidden: Number of recurrent hidden neurons
        :type hidden: int
        """
        self._hidden = hidden

    def genome_length(self, input_count: int, output_count: int) -> int:
        return RNNBrain.genome_length(input_count, self._hidden, output_count)

    def build(
        self, input_count: int, output_count: int, genome: list[float]
    ) -> Brain:
        return RNNBrain(input_count, self._hidden, output_count, genome)
