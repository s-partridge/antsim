"""
Brains: genome-driven neural networks.

A Brain maps sensor inputs to raw output activations; the species'
motor model interprets those outputs as movement. Brains are built from
flat float genomes so the genetic algorithm never needs to know network
structure — crossover and mutation operate on plain lists.

Topology is no longer fixed here: layer sizes come from the species
definition (input count from its senses, output count from its motors,
hidden layers from the species itself).

Because evolution is the only trainer, recurrence costs nothing extra:
there is no backpropagation through time, so recurrent weights are
just more genes in the flat genome.

Brains come in two flavours of the same thing. A Brain is one
creature's network, built from one genome — the readable reference
implementation. A BrainBatch is a whole population's worth, built from
all their genomes at once: same species, same topology, differing only
in weights, which is exactly the shape that lets an implementation
stack them into arrays and think for everyone in one pass. The World
always talks to a batch; the default batch just loops over scalar
brains, so an architecture only needs a fast batch if it wants one.

Classes:
    Brain: ABC for genome-driven brains
    MLPBrain: Feedforward tanh MLP
    RNNBrain: Elman-style recurrent network with per-lifetime state
    SetBrain: Shared per-entity encoder + sum pool + any flat core
    WhiskerConvBrain: Circular convolution over a whisker retina +
                      any flat core
    AttentionBrain: Learned-query attention pooling + any flat core
    PooledInput: The pool, presented to a set brain's core as senses
    BrainBatch: ABC for thinking on behalf of a whole population
    ScalarBrainBatch: Default BrainBatch — a list of Brains, looped
    MLPBrainBatch: Vectorized MLPBrain for a whole population
    RNNBrainBatch: Vectorized RNNBrain for a whole population
    SetBrainBatch: Vectorized SetBrain for a whole population
    WhiskerConvBrainBatch: Vectorized WhiskerConvBrain for a whole
                           population
    AttentionBrainBatch: Vectorized AttentionBrain for a whole
                         population
    BrainSpec: ABC describing a brain architecture for a Species
    MLPSpec: BrainSpec for MLPBrain
    RNNSpec: BrainSpec for RNNBrain
    SetSpec: Base BrainSpec for SetBrain, holding a core spec
    SetBrainSpec: SetSpec with an MLP core
    SetRNNSpec: SetSpec with an RNN core
    WhiskerConvSpec: Base BrainSpec for WhiskerConvBrain
    ConvBrainSpec: WhiskerConvSpec with an MLP core
    ConvRNNSpec: WhiskerConvSpec with an RNN core
    AttentionSpec: Base BrainSpec for AttentionBrain
    AttnBrainSpec: AttentionSpec with an MLP core
    AttnRNNSpec: AttentionSpec with an RNN core

Functions:
    whisker_retina: Bin entity tuples into a circular direction retina
    whisker_retina_all: The retina for a whole population at once
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from antsim.senses import EntitySenses, Senses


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

        :param inputs: Sensor values from the species' senses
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


# Channels each whisker cell carries: total prox-weighted mass, and
# the same mass weighted again by kind tag — the ratio recovers "what,
# on average, is in this direction" while the first stays "how much".
RETINA_CHANNELS = 2


def whisker_retina(
    entities: list[list[float]], whisker_count: int
) -> list[list[float]]:
    """
    Bin egocentric entity tuples into a circular whisker retina.

    Each whisker is a direction cell; an entity deposits into the two
    whiskers its bearing falls between, split linearly by angular
    distance (so a pellet drifting across a boundary fades from one
    cell into the next instead of popping). Deposits are weighted by
    proximity: near entities read louder, and total deposited mass is
    conserved regardless of where bearings fall.

    The retina is what makes convolution possible downstream: bearing
    becomes *position* (which cell), so "where" is geometry rather
    than a value the network must disentangle arithmetically.

    :param entities: Egocentric tuples [sin, cos, proximity, kind]
    :type entities: list[list[float]]
    :param whisker_count: Number of direction cells around the circle
    :type whisker_count: int
    :returns: whisker_count rows of [mass, kind_mass], bearing order
              -pi to pi (directly behind first, ahead in the middle)
    :rtype: list[list[float]]
    """
    retina = [[0.0] * RETINA_CHANNELS for _ in range(whisker_count)]

    for sin_b, cos_b, proximity, kind in entities:
        bearing = math.atan2(sin_b, cos_b)
        # Position in whisker units, offset so a whisker's center (not
        # its edge) is where an entity deposits into it alone.
        position = (bearing + math.pi) / (2 * math.pi) * whisker_count - 0.5
        lower = math.floor(position)
        upper_share = position - lower

        for index, share in (
            (lower % whisker_count, 1.0 - upper_share),
            ((lower + 1) % whisker_count, upper_share),
        ):
            deposit = share * proximity
            retina[index][0] += deposit
            retina[index][1] += deposit * kind

    return retina


def whisker_retina_all(
    tuples: np.ndarray, visible: np.ndarray, whisker_count: int
) -> np.ndarray:
    """
    whisker_retina for a whole population at once.

    Consumes the dense (C, E, 4) tuples and (C, E) visibility mask an
    EntityVision suite produces. Invisible entities are masked out of
    the deposit weights — exact, because deposits are pure
    multiply-adds with no bias to leak (contrast the mask-after-
    activation rule in SetBrainBatch, which exists because tanh(bias)
    is not zero).

    :param tuples: Dense (C, E, 4) entity tuples, garbage where masked
    :type tuples: np.ndarray
    :param visible: (C, E) boolean visibility mask
    :type visible: np.ndarray
    :param whisker_count: Number of direction cells around the circle
    :type whisker_count: int
    :returns: (C, whisker_count, RETINA_CHANNELS) retina stack
    :rtype: np.ndarray
    """
    creatures, entity_count = visible.shape
    retina = np.zeros((creatures, whisker_count, RETINA_CHANNELS))
    if entity_count == 0:
        return retina

    bearing = np.arctan2(tuples[:, :, 0], tuples[:, :, 1])
    position = (bearing + np.pi) / (2 * np.pi) * whisker_count - 0.5
    lower = np.floor(position).astype(int)
    upper_share = position - lower

    proximity = tuples[:, :, 2] * visible
    kind = tuples[:, :, 3]

    rows = np.repeat(np.arange(creatures)[:, None], entity_count, axis=1)
    for index, deposit in (
        (lower % whisker_count, (1.0 - upper_share) * proximity),
        ((lower + 1) % whisker_count, upper_share * proximity),
    ):
        np.add.at(retina, (rows, index, 0), deposit)
        np.add.at(retina, (rows, index, 1), deposit * kind)

    return retina


@dataclass(frozen=True)
class PooledInput:
    """
    The pooled vector, presented to a set brain's core as its senses.

    A set brain's core is an ordinary flat brain whose input happens to
    be the pool plus extras rather than a sensor suite. Flat specs size
    themselves from a suite's input_count, so this stands in as one —
    the pool really is what the core perceives.
    """

    input_count: int


def _encoder_gene_count(tuple_width: int, encoder_out: int) -> int:
    """
    Genes a set brain's encoder needs: weights plus a bias, per lane.

    :param tuple_width: Floats per entity tuple
    :type tuple_width: int
    :param encoder_out: Feature lanes per entity
    :type encoder_out: int
    :returns: Number of encoder genes
    :rtype: int
    """
    return (tuple_width + 1) * encoder_out


class SetBrain(Brain):
    """
    Set-pooling brain: a shared per-entity encoder, an order-blind sum
    pool, and a flat core.

    Each perceived entity's tuple runs through the same single-layer
    tanh encoder — one set of weights, applied to every entity (a Deep
    Sets encoder; note this is not a convolution: entities carry no
    positions to slide a kernel over). The resulting feature vectors are
    summed elementwise into a fixed-size pooled vector: permutation-
    invariant, defined for any entity count including zero (the pool is
    then the zero vector), and additive — clusters read louder than
    singletons. The pool is concatenated with the extras vector and fed
    to the core.

    The core is any flat brain: an MLP for a reflex, an RNN when the
    creature needs to remember what it saw. The encoder turns a set
    into a vector; what happens to that vector is the core's business.

    forward() consumes the (entities, extras) pair produced by an
    EntitySenses suite, not a flat vector — pair this brain only with
    that sensor family.

    Genome layout: the encoder's genes (weights then bias, per feature
    lane), followed by the core's own genes.
    """

    def __init__(
        self,
        tuple_width: int,
        extras_count: int,
        encoder_out: int,
        core: "BrainSpec",
        output_count: int,
        genome: list[float],
    ) -> None:
        """
        Build the network from a genome.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed self-referential inputs appended to
                             the pool
        :type extras_count: int
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genome: Flat float list, length genome_length(...)
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        expected = SetBrain.genome_length(
            tuple_width, extras_count, encoder_out, core, output_count
        )
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != required {expected} for "
                f"SetBrain({tuple_width}, {extras_count}, {encoder_out}, "
                f"{core}, {output_count})"
            )

        # Encoder: (weights, bias) per feature lane, shared by all entities.
        self._encoder: list[tuple[list[float], float]] = []
        idx = 0
        for _ in range(encoder_out):
            weights = genome[idx:idx + tuple_width]
            idx += tuple_width
            bias = genome[idx]
            idx += 1
            self._encoder.append((weights, bias))

        self._core = core.build(
            PooledInput(encoder_out + extras_count), output_count, genome[idx:]
        )

    @staticmethod
    def genome_length(
        tuple_width: int,
        extras_count: int,
        encoder_out: int,
        core: "BrainSpec",
        output_count: int,
    ) -> int:
        """
        Compute the genome size a set-brain topology requires.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed inputs appended to the pool
        :type extras_count: int
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """
        return _encoder_gene_count(tuple_width, encoder_out) + core.genome_length(
            PooledInput(encoder_out + extras_count), output_count
        )

    def forward(self, inputs) -> list[float]:
        entities, extras = inputs

        pooled = [0.0] * len(self._encoder)
        for entity in entities:
            for lane, (weights, bias) in enumerate(self._encoder):
                pooled[lane] += math.tanh(
                    sum(w * x for w, x in zip(weights, entity)) + bias
                )

        return self._core.forward(pooled + list(extras))


def _kernel_gene_count(kernel: int, filters: int) -> int:
    """
    Genes a whisker convolution needs: a kernel spanning `kernel`
    whiskers x RETINA_CHANNELS channels, plus a bias, per filter.

    :param kernel: Whiskers the kernel spans
    :type kernel: int
    :param filters: Number of filters (detectors)
    :type filters: int
    :returns: Number of convolution genes
    :rtype: int
    """
    return filters * (kernel * RETINA_CHANNELS + 1)


class WhiskerConvBrain(Brain):
    """
    Whisker convolution brain: a circular convolution over a soft
    whisker retina, feeding a flat core.

    Perceived entities are binned into a circular retina of direction
    cells (see whisker_retina) — bearing becomes position, proximity
    becomes brightness. One small evolved kernel then slides over the
    whiskers with the same weights at every direction and circular
    wrap at the rear seam: a genuine convolution, whose weight sharing
    means "cluster slightly further left" fires the same detector one
    whisker over. No direction carries built-in meaning.

    Each filter's activation at each whisker position is kept (not
    pooled away), so the core reads a per-direction feature map plus
    the extras vector. The core is any flat brain, exactly as with
    SetBrain.

    forward() consumes the (entities, extras) pair produced by an
    EntitySenses suite with the standard [sin, cos, proximity, kind]
    tuple layout.

    Genome layout: per filter, kernel x RETINA_CHANNELS weights
    (whisker-major, channel-minor) then one bias; followed by the
    core's own genes.
    """

    def __init__(
        self,
        extras_count: int,
        whiskers: int,
        kernel: int,
        filters: int,
        core: "BrainSpec",
        output_count: int,
        genome: list[float],
    ) -> None:
        """
        Build the network from a genome.

        :param extras_count: Fixed self-referential inputs appended to
                             the feature map
        :type extras_count: int
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans (odd keeps it centered)
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param core: Spec for the flat brain behind the feature map
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genome: Flat float list, length genome_length(...)
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        expected = WhiskerConvBrain.genome_length(
            extras_count, whiskers, kernel, filters, core, output_count
        )
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != required {expected} for "
                f"WhiskerConvBrain({extras_count}, {whiskers}, {kernel}, "
                f"{filters}, {core}, {output_count})"
            )

        self._whiskers = whiskers
        self._kernel = kernel

        # One (weights, bias) per filter; weights[j][c] spans the
        # kernel's whisker window j and retina channel c.
        self._filters: list[tuple[list[list[float]], float]] = []
        idx = 0
        for _ in range(filters):
            weights = [
                genome[idx + j * RETINA_CHANNELS:
                       idx + (j + 1) * RETINA_CHANNELS]
                for j in range(kernel)
            ]
            idx += kernel * RETINA_CHANNELS
            bias = genome[idx]
            idx += 1
            self._filters.append((weights, bias))

        self._core = core.build(
            PooledInput(whiskers * filters + extras_count),
            output_count,
            genome[idx:],
        )

    @staticmethod
    def genome_length(
        extras_count: int,
        whiskers: int,
        kernel: int,
        filters: int,
        core: "BrainSpec",
        output_count: int,
    ) -> int:
        """
        Compute the genome size a whisker-conv topology requires.

        :param extras_count: Fixed inputs appended to the feature map
        :type extras_count: int
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param core: Spec for the flat brain behind the feature map
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """
        return _kernel_gene_count(kernel, filters) + core.genome_length(
            PooledInput(whiskers * filters + extras_count), output_count
        )

    def forward(self, inputs) -> list[float]:
        entities, extras = inputs
        retina = whisker_retina(entities, self._whiskers)

        # Circular convolution: the same kernel at every whisker,
        # window centered and wrapping at the rear seam. The feature
        # map is flattened whisker-major, filter-minor.
        half = self._kernel // 2
        feature_map = []
        for position in range(self._whiskers):
            window = [
                retina[(position + j - half) % self._whiskers]
                for j in range(self._kernel)
            ]
            for weights, bias in self._filters:
                feature_map.append(math.tanh(
                    sum(
                        w * x
                        for row, cell in zip(weights, window)
                        for w, x in zip(row, cell)
                    )
                    + bias
                ))

        return self._core.forward(feature_map + list(extras))


def _attention_gene_counts(
    tuple_width: int, queries: int, dim: int
) -> tuple[int, int, int, int]:
    """
    Gene counts for an attention brain's four leading blocks.

    :param tuple_width: Floats per entity tuple
    :type tuple_width: int
    :param queries: Number of learned queries
    :type queries: int
    :param dim: Key/value width
    :type dim: int
    :returns: (query, key map, value map, null token) gene counts
    :rtype: tuple[int, int, int, int]
    """
    return (
        queries * dim,           # the queries themselves
        dim * (tuple_width + 1), # key map: weights + bias per key lane
        dim * (tuple_width + 1), # value map: weights + bias per lane
        2 * dim,                 # null token: its key, then its value
    )


class AttentionBrain(Brain):
    """
    Learned-query attention pooling: entities compete for attention
    instead of being blindly summed.

    Every entity is mapped by shared evolved key and value maps; each
    of Q learned queries then softmax-attends over the keys and pools
    the values by its attention weights. Where the set brain's sum
    weights every entity equally, a query can learn to key on
    proximity (or kind, or bearing) and pool the features of exactly
    the entities it cares about — the per-entity multiplication a sum
    pool cannot express.

    A learned null token competes in every softmax alongside the real
    entities. It exists for two reasons. Softmax normalizes, so
    without it two identical pellets would pool exactly like one —
    the null token restores density sensitivity, because more real
    entities win more attention mass away from it. And it makes the
    empty set well-defined: with nothing visible, all attention lands
    on the null token and the pool is its (learned) value, not a 0/0.

    forward() consumes the (entities, extras) pair produced by an
    EntitySenses suite.

    Genome layout: Q x dim query genes, key map (weights then bias per
    lane), value map (same), null token (key then value), then the
    core's own genes.
    """

    def __init__(
        self,
        tuple_width: int,
        extras_count: int,
        queries: int,
        dim: int,
        core: "BrainSpec",
        output_count: int,
        genome: list[float],
    ) -> None:
        """
        Build the network from a genome.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed inputs appended to the pool
        :type extras_count: int
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genome: Flat float list, length genome_length(...)
        :type genome: list[float]
        :raises ValueError: If the genome is the wrong length
        """
        expected = AttentionBrain.genome_length(
            tuple_width, extras_count, queries, dim, core, output_count
        )
        if len(genome) != expected:
            raise ValueError(
                f"Genome length {len(genome)} != required {expected} for "
                f"AttentionBrain({tuple_width}, {extras_count}, {queries}, "
                f"{dim}, {core}, {output_count})"
            )

        self._dim = dim
        q_genes, k_genes, v_genes, _ = _attention_gene_counts(
            tuple_width, queries, dim
        )

        idx = 0
        self._queries = [
            genome[idx + q * dim:idx + (q + 1) * dim] for q in range(queries)
        ]
        idx += q_genes

        # Key and value maps: (weights, bias) per lane, like an encoder.
        self._key_map, self._value_map = [], []
        for target in (self._key_map, self._value_map):
            for _ in range(dim):
                weights = genome[idx:idx + tuple_width]
                idx += tuple_width
                target.append((weights, genome[idx]))
                idx += 1

        self._null_key = genome[idx:idx + dim]
        idx += dim
        self._null_value = [math.tanh(g) for g in genome[idx:idx + dim]]
        idx += dim

        self._core = core.build(
            PooledInput(queries * dim + extras_count), output_count, genome[idx:]
        )

    @staticmethod
    def genome_length(
        tuple_width: int,
        extras_count: int,
        queries: int,
        dim: int,
        core: "BrainSpec",
        output_count: int,
    ) -> int:
        """
        Compute the genome size an attention topology requires.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed inputs appended to the pool
        :type extras_count: int
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """
        return sum(
            _attention_gene_counts(tuple_width, queries, dim)
        ) + core.genome_length(
            PooledInput(queries * dim + extras_count), output_count
        )

    def forward(self, inputs) -> list[float]:
        entities, extras = inputs

        # Keys stay linear (the softmax normalizes them); values are
        # tanh-bounded so the pool can't run away. The null token
        # joins both lists as one more competitor.
        keys = [
            [sum(w * x for w, x in zip(weights, e)) + bias
             for weights, bias in self._key_map]
            for e in entities
        ] + [self._null_key]
        values = [
            [math.tanh(sum(w * x for w, x in zip(weights, e)) + bias)
             for weights, bias in self._value_map]
            for e in entities
        ] + [self._null_value]

        scale = math.sqrt(self._dim)
        pooled: list[float] = []
        for query in self._queries:
            scores = [
                sum(q * k for q, k in zip(query, key)) / scale for key in keys
            ]
            peak = max(scores)
            exps = [math.exp(s - peak) for s in scores]
            total = sum(exps)
            pooled.extend(
                sum(e / total * v[lane] for e, v in zip(exps, values))
                for lane in range(self._dim)
            )

        return self._core.forward(pooled + list(extras))


class BrainBatch(ABC):
    """
    Abstract base class for thinking on behalf of a whole population.

    One instance covers every creature of one species, in genome order
    — the same order World spawns creatures in, so index i is
    creature i throughout. Any per-creature state (an RNN's memory)
    lives here, one row per creature, and is discarded when the batch
    is rebuilt at spawn.

    Implementations are free to stack the population's weights into
    arrays and think in a handful of operations; the point of the
    interface is that World neither knows nor cares whether that
    happened.
    """

    @abstractmethod
    def forward_all(self, inputs: list) -> list[list[float]]:
        """
        Map every creature's sensory input to its output activations.

        :param inputs: One entry per creature, in genome order, in
                       whatever form the paired senses produce
        :type inputs: list
        :returns: One output activation vector per creature, same order
        :rtype: list[list[float]]
        """


class ScalarBrainBatch(BrainBatch):
    """
    Default BrainBatch: a list of independent Brains, looped.

    Correct for any architecture and the reference every faster batch
    is measured against, but it pays Python's per-creature interpreter
    overhead — an architecture that cares overrides
    BrainSpec.build_batch with something vectorized.
    """

    def __init__(self, brains: list[Brain]) -> None:
        """
        :param brains: One brain per creature, in genome order
        :type brains: list[Brain]
        """
        self._brains = brains

    def forward_all(self, inputs: list) -> list[list[float]]:
        return [
            brain.forward(creature_inputs)
            for brain, creature_inputs in zip(self._brains, inputs)
        ]


class MLPBrainBatch(BrainBatch):
    """
    Vectorized MLPBrain for a whole population.

    Each layer's weights stack into one (C, out, in) tensor, so the
    population's whole forward pass is two array operations per layer.

    Accepts either the (C, input_count) array a vectorized suite
    produces or a plain list of per-creature vectors, so a suite that
    hasn't been vectorized still works.
    """

    def __init__(self, layer_sizes: tuple[int, ...], genomes: list[list[float]]) -> None:
        """
        Stack a population's genomes into per-layer weight tensors.

        Slices exactly as MLPBrain does one genome — per output neuron,
        n_in weights then a bias — across every genome at once.

        :param layer_sizes: Neuron counts per layer, inputs first
        :type layer_sizes: tuple[int, ...]
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        """
        stacked = np.array(genomes, dtype=float)
        count = stacked.shape[0]

        self._layers: list[tuple[np.ndarray, np.ndarray]] = []
        index = 0
        for n_in, n_out in zip(layer_sizes, layer_sizes[1:]):
            size = (n_in + 1) * n_out
            block = stacked[:, index:index + size].reshape(count, n_out, n_in + 1)
            self._layers.append((block[:, :, :n_in], block[:, :, n_in]))
            index += size

    def forward_all(self, inputs) -> list[list[float]]:
        activations = np.asarray(inputs, dtype=float)
        for weights, bias in self._layers:
            activations = np.tanh(
                np.einsum("coi,ci->co", weights, activations) + bias
            )
        return activations.tolist()


class RNNBrainBatch(BrainBatch):
    """
    Vectorized RNNBrain for a whole population.

    Hidden state is one (C, hidden) array — every creature's memory in
    a single tensor, advanced together each tick and discarded when the
    batch is rebuilt at spawn.
    """

    def __init__(
        self,
        input_count: int,
        hidden_count: int,
        output_count: int,
        genomes: list[list[float]],
    ) -> None:
        """
        Stack a population's genomes into weight tensors.

        Slices exactly as RNNBrain does one genome — per hidden neuron,
        input weights then recurrent weights then a bias, followed by a
        standard output layer — across every genome at once.

        :param input_count: Number of sensor inputs
        :type input_count: int
        :param hidden_count: Number of recurrent hidden neurons
        :type hidden_count: int
        :param output_count: Number of outputs
        :type output_count: int
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        """
        stacked = np.array(genomes, dtype=float)
        count = stacked.shape[0]

        hidden_genes = (input_count + hidden_count + 1) * hidden_count
        hidden = stacked[:, :hidden_genes].reshape(
            count, hidden_count, input_count + hidden_count + 1
        )
        self._input_weights = hidden[:, :, :input_count]
        self._recurrent_weights = hidden[:, :, input_count:input_count + hidden_count]
        self._hidden_bias = hidden[:, :, -1]

        output = stacked[:, hidden_genes:].reshape(
            count, output_count, hidden_count + 1
        )
        self._output_weights = output[:, :, :hidden_count]
        self._output_bias = output[:, :, hidden_count]

        self._state = np.zeros((count, hidden_count))

    def forward_all(self, inputs) -> list[list[float]]:
        activations = np.asarray(inputs, dtype=float)

        self._state = np.tanh(
            np.einsum("chi,ci->ch", self._input_weights, activations)
            + np.einsum("chk,ck->ch", self._recurrent_weights, self._state)
            + self._hidden_bias
        )

        return np.tanh(
            np.einsum("coh,ch->co", self._output_weights, self._state)
            + self._output_bias
        ).tolist()


class SetBrainBatch(BrainBatch):
    """
    Vectorized SetBrain for a whole population.

    Every creature shares the topology and differs only in weights, so
    the population's encoders stack into one (C, lanes, width) tensor
    and each core layer into one (C, out, in) tensor. The entire
    population then perceives, pools, and thinks in a handful of array
    operations, with no Python loop over creatures or entities.

    Consumes the (tuples, visible, extras) arrays EntityVision.sense_all
    produces. Agreement with the scalar SetBrain is pinned by
    test_set_brain.py.
    """

    def __init__(
        self,
        tuple_width: int,
        extras_count: int,
        encoder_out: int,
        core: "BrainSpec",
        output_count: int,
        genomes: list[list[float]],
    ) -> None:
        """
        Stack a population's encoders and delegate the core.

        Slices exactly as SetBrain does one genome — the encoder lanes,
        then whatever the core claims — across every genome at once. The
        core's own batch does the rest, and since flat batches already
        take a (C, inputs) array, the pool feeds straight into one.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed inputs appended to the pool
        :type extras_count: int
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        """
        stacked = np.array(genomes, dtype=float)
        count = stacked.shape[0]

        encoder_genes = _encoder_gene_count(tuple_width, encoder_out)
        encoder = stacked[:, :encoder_genes].reshape(
            count, encoder_out, tuple_width + 1
        )
        self._encoder_weights = encoder[:, :, :tuple_width]
        self._encoder_bias = encoder[:, :, tuple_width]

        self._core = core.build_batch(
            PooledInput(encoder_out + extras_count),
            output_count,
            stacked[:, encoder_genes:],
        )

    def forward_all(self, inputs) -> list[list[float]]:
        tuples, visible, extras = inputs

        # Encode every creature's every entity against that creature's
        # own encoder: c=creature, f=entity, j=tuple element, l=lane.
        features = np.tanh(
            np.einsum("cfj,clj->cfl", tuples, self._encoder_weights)
            + self._encoder_bias[:, None, :]
        )

        # Mask AFTER the activation, never before. The encoder carries a
        # bias, so an invisible entity zeroed at the input would still
        # emit tanh(bias) and leak into the pool — the pool would then
        # track total food in the world rather than what is visible.
        # Zeroing the features is exact: 0 x finite is exactly 0, and
        # adding it to a sum changes nothing.
        pooled = (features * visible[:, :, None]).sum(axis=1)

        return self._core.forward_all(np.concatenate((pooled, extras), axis=1))


class WhiskerConvBrainBatch(BrainBatch):
    """
    Vectorized WhiskerConvBrain for a whole population.

    The population's kernels stack into one (C, filters, kernel,
    channels) tensor; the retina is built for everyone at once and the
    circular windows are gathered with one modular index table, so the
    whole convolution is a single einsum.

    Consumes the (tuples, visible, extras) arrays EntityVision.sense_all
    produces. Agreement with the scalar WhiskerConvBrain is pinned by
    test_whisker_conv.py.
    """

    def __init__(
        self,
        extras_count: int,
        whiskers: int,
        kernel: int,
        filters: int,
        core: "BrainSpec",
        output_count: int,
        genomes: list[list[float]],
    ) -> None:
        """
        Stack a population's kernels and delegate the core.

        Slices exactly as WhiskerConvBrain does one genome — per
        filter, kernel x channels weights then a bias — across every
        genome at once.

        :param extras_count: Fixed inputs appended to the feature map
        :type extras_count: int
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param core: Spec for the flat brain behind the feature map
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        """
        stacked = np.array(genomes, dtype=float)
        count = stacked.shape[0]

        kernel_genes = _kernel_gene_count(kernel, filters)
        per_filter = kernel * RETINA_CHANNELS + 1
        block = stacked[:, :kernel_genes].reshape(count, filters, per_filter)
        self._weights = block[:, :, :kernel * RETINA_CHANNELS].reshape(
            count, filters, kernel, RETINA_CHANNELS
        )
        self._bias = block[:, :, -1]

        self._whiskers = whiskers
        # window_index[s, j] is the whisker the kernel's j-th tap reads
        # when centered on whisker s, with circular wrap.
        offsets = np.arange(kernel) - kernel // 2
        self._window_index = (
            np.arange(whiskers)[:, None] + offsets[None, :]
        ) % whiskers

        self._core = core.build_batch(
            PooledInput(whiskers * filters + extras_count),
            output_count,
            stacked[:, kernel_genes:],
        )

    def forward_all(self, inputs) -> list[list[float]]:
        tuples, visible, extras = inputs

        retina = whisker_retina_all(tuples, visible, self._whiskers)

        # windows: (C, whiskers, kernel, channels) — every kernel
        # position's view, gathered by the precomputed circular index.
        windows = retina[:, self._window_index, :]
        feature_map = np.tanh(
            np.einsum("cskx,cfkx->csf", windows, self._weights)
            + self._bias[:, None, :]
        )

        # Flatten whisker-major, filter-minor — the scalar order.
        flat = feature_map.reshape(feature_map.shape[0], -1)
        return self._core.forward_all(np.concatenate((flat, extras), axis=1))


class AttentionBrainBatch(BrainBatch):
    """
    Vectorized AttentionBrain for a whole population.

    Keys, values, and attention weights for every creature-entity pair
    are computed in a handful of einsums. Invisible entities are
    masked to -inf *before* the softmax, so they carry exactly zero
    attention weight; the null token is always visible, which keeps
    every softmax row finite and makes the empty set need no special
    case.

    Consumes the (tuples, visible, extras) arrays EntityVision.sense_all
    produces. Agreement with the scalar AttentionBrain is pinned by
    test_attention.py.
    """

    def __init__(
        self,
        tuple_width: int,
        extras_count: int,
        queries: int,
        dim: int,
        core: "BrainSpec",
        output_count: int,
        genomes: list[list[float]],
    ) -> None:
        """
        Stack a population's attention blocks and delegate the core.

        Slices exactly as AttentionBrain does one genome — queries,
        key map, value map, null token — across every genome at once.

        :param tuple_width: Floats per entity tuple
        :type tuple_width: int
        :param extras_count: Fixed inputs appended to the pool
        :type extras_count: int
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        :param output_count: Number of outputs
        :type output_count: int
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        """
        stacked = np.array(genomes, dtype=float)
        count = stacked.shape[0]
        self._dim = dim

        q_genes, k_genes, v_genes, n_genes = _attention_gene_counts(
            tuple_width, queries, dim
        )

        idx = 0
        self._queries = stacked[:, :q_genes].reshape(count, queries, dim)
        idx += q_genes

        key_block = stacked[:, idx:idx + k_genes].reshape(
            count, dim, tuple_width + 1
        )
        self._key_weights = key_block[:, :, :tuple_width]
        self._key_bias = key_block[:, :, tuple_width]
        idx += k_genes

        value_block = stacked[:, idx:idx + v_genes].reshape(
            count, dim, tuple_width + 1
        )
        self._value_weights = value_block[:, :, :tuple_width]
        self._value_bias = value_block[:, :, tuple_width]
        idx += v_genes

        self._null_key = stacked[:, idx:idx + dim]
        self._null_value = np.tanh(stacked[:, idx + dim:idx + 2 * dim])
        idx += n_genes

        self._core = core.build_batch(
            PooledInput(queries * dim + extras_count),
            output_count,
            stacked[:, idx:],
        )

    def forward_all(self, inputs) -> list[list[float]]:
        tuples, visible, extras = inputs

        keys = (
            np.einsum("cew,cdw->ced", tuples, self._key_weights)
            + self._key_bias[:, None, :]
        )
        values = np.tanh(
            np.einsum("cew,cdw->ced", tuples, self._value_weights)
            + self._value_bias[:, None, :]
        )

        # The null token joins as one more (always-visible) entity.
        keys = np.concatenate((keys, self._null_key[:, None, :]), axis=1)
        values = np.concatenate((values, self._null_value[:, None, :]), axis=1)
        contenders = np.concatenate(
            (visible, np.ones((visible.shape[0], 1), dtype=bool)), axis=1
        )

        scores = np.einsum(
            "cqd,ced->cqe", self._queries, keys
        ) / math.sqrt(self._dim)
        # Mask BEFORE the softmax: -inf exponentiates to exactly zero
        # attention. The null token keeps every row's max finite.
        masked = np.where(contenders[:, None, :], scores, -np.inf)
        weights = np.exp(masked - masked.max(axis=2, keepdims=True))
        weights /= weights.sum(axis=2, keepdims=True)

        pooled = np.einsum("cqe,ced->cqd", weights, values)
        flat = pooled.reshape(pooled.shape[0], -1)
        return self._core.forward_all(np.concatenate((flat, extras), axis=1))


class BrainSpec(ABC):
    """
    Architecture description a Species carries instead of a live brain.

    Brains are stateful and per-creature, so species hold a spec that
    can size genomes and stamp out fresh brain instances at spawn time.
    Specs receive the species' senses (each asks it for the input shape
    it understands — flat specs need input_count, set specs need
    tuple_width/extras_count, so mismatched pairings fail loudly at
    assembly) and the motors' output count.
    """

    @abstractmethod
    def genome_length(self, senses: "Senses | EntitySenses", output_count: int) -> int:
        """
        Genome size this architecture needs for given senses and outputs.

        :param senses: The species' sensor suite, defining input shape
        :type senses: Senses or EntitySenses
        :param output_count: Number of motor outputs
        :type output_count: int
        :returns: Total number of floats in a valid genome
        :rtype: int
        """

    def genome_segments(
        self, senses: "Senses | EntitySenses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """
        The genome's co-adapted modules, as named gene-index groups.

        Structure-aware crossover (crossover.py) recombines within each
        segment independently, so segments should follow the module
        boundaries of the architecture: layers, recurrent vs. input
        weights, encoders. Indices need not be contiguous but must not
        overlap between segments.

        The default is one undivided segment — correct for any
        architecture, and under modular crossover it degenerates to
        plain single-point recombination. Structured architectures
        override it.

        :param senses: The species' sensor suite, defining input shape
        :type senses: Senses or EntitySenses
        :param output_count: Number of motor outputs
        :type output_count: int
        :returns: Named gene-index groups covering the genome
        :rtype: list[tuple[str, list[int]]]
        """
        return [
            ("genome", list(range(self.genome_length(senses, output_count))))
        ]

    @abstractmethod
    def build(
        self, senses: "Senses | EntitySenses", output_count: int, genome: list[float]
    ) -> Brain:
        """
        Construct a fresh brain instance from a genome.

        :param senses: The species' sensor suite, defining input shape
        :type senses: Senses or EntitySenses
        :param output_count: Number of motor outputs
        :type output_count: int
        :param genome: Flat float genome
        :type genome: list[float]
        :returns: A new brain for one creature lifetime
        :rtype: Brain
        """

    def build_batch(
        self,
        senses: "Senses | EntitySenses",
        output_count: int,
        genomes: list[list[float]],
    ) -> BrainBatch:
        """
        Construct a batch covering a whole population.

        The default stacks nothing — it wraps one scalar brain per
        genome — so every architecture works out of the box and only
        those that want speed override this.

        :param senses: The species' sensor suite, defining input shape
        :type senses: Senses or EntitySenses
        :param output_count: Number of motor outputs
        :type output_count: int
        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        :returns: A batch that thinks for the whole population
        :rtype: BrainBatch
        """
        return ScalarBrainBatch(
            [self.build(senses, output_count, genome) for genome in genomes]
        )


class MLPSpec(BrainSpec):
    """BrainSpec for a feedforward MLP with the given hidden layers."""

    def __init__(self, hidden: tuple[int, ...]) -> None:
        """
        :param hidden: Hidden layer sizes, e.g. (6,) or (8, 4)
        :type hidden: tuple[int, ...]
        """
        self._hidden = hidden

    def _layer_sizes(
        self, senses: "Senses", output_count: int
    ) -> tuple[int, ...]:
        return (senses.input_count, *self._hidden, output_count)

    def genome_length(self, senses: "Senses", output_count: int) -> int:
        return MLPBrain.genome_length(self._layer_sizes(senses, output_count))

    def genome_segments(
        self, senses: "Senses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """One segment per layer transition, in genome order."""
        sizes = self._layer_sizes(senses, output_count)
        segments = []
        offset = 0
        for number, (n_in, n_out) in enumerate(zip(sizes, sizes[1:]), start=1):
            size = (n_in + 1) * n_out
            segments.append(
                (f"layer{number}", list(range(offset, offset + size)))
            )
            offset += size
        return segments

    def build(
        self, senses: "Senses", output_count: int, genome: list[float]
    ) -> Brain:
        return MLPBrain(self._layer_sizes(senses, output_count), genome)

    def build_batch(
        self, senses: "Senses", output_count: int, genomes: list[list[float]]
    ) -> BrainBatch:
        return MLPBrainBatch(self._layer_sizes(senses, output_count), genomes)


class RNNSpec(BrainSpec):
    """BrainSpec for an Elman RNN with the given hidden neuron count."""

    def __init__(self, hidden: int) -> None:
        """
        :param hidden: Number of recurrent hidden neurons
        :type hidden: int
        """
        self._hidden = hidden

    def genome_length(self, senses: "Senses", output_count: int) -> int:
        return RNNBrain.genome_length(senses.input_count, self._hidden, output_count)

    def genome_segments(
        self, senses: "Senses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """
        Feedforward and recurrent machinery split apart.

        The genome interleaves per hidden neuron (input weights,
        recurrent weights, bias — see RNNBrain), so the input and
        recurrent segments are strided through the hidden block rather
        than contiguous. They are separate co-adapted machines — what
        the network sees vs. what it remembers — and recombine
        independently.
        """
        inputs = senses.input_count
        hidden = self._hidden
        input_weights: list[int] = []
        recurrent_weights: list[int] = []
        hidden_biases: list[int] = []
        for neuron in range(hidden):
            base = neuron * (inputs + hidden + 1)
            input_weights.extend(range(base, base + inputs))
            recurrent_weights.extend(range(base + inputs, base + inputs + hidden))
            hidden_biases.append(base + inputs + hidden)

        hidden_genes = (inputs + hidden + 1) * hidden
        output_genes = (hidden + 1) * output_count
        return [
            ("input_weights", input_weights),
            ("recurrent_weights", recurrent_weights),
            ("hidden_biases", hidden_biases),
            ("output_layer", list(range(hidden_genes, hidden_genes + output_genes))),
        ]

    def build(
        self, senses: "Senses", output_count: int, genome: list[float]
    ) -> Brain:
        return RNNBrain(senses.input_count, self._hidden, output_count, genome)

    def build_batch(
        self, senses: "Senses", output_count: int, genomes: list[list[float]]
    ) -> BrainBatch:
        return RNNBrainBatch(
            senses.input_count, self._hidden, output_count, genomes
        )


class SetSpec(BrainSpec):
    """
    Base BrainSpec for a SetBrain; pair with an EntitySenses suite.

    Holds the encoder width and a spec for the flat core behind the
    pool. Subclasses exist to name a core in the species file, since a
    section's keys are the constructor's own parameters and a nested
    spec is not something an INI value can spell.
    """

    def __init__(self, encoder_out: int, core: BrainSpec) -> None:
        """
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        """
        self._encoder_out = encoder_out
        self._core = core

    def genome_length(self, senses: "EntitySenses", output_count: int) -> int:
        return SetBrain.genome_length(
            senses.tuple_width,
            senses.extras_count,
            self._encoder_out,
            self._core,
            output_count,
        )

    def genome_segments(
        self, senses: "EntitySenses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """The shared encoder, then the core's own segments shifted."""
        encoder_genes = _encoder_gene_count(
            senses.tuple_width, self._encoder_out
        )
        segments = [("encoder", list(range(encoder_genes)))]
        core_segments = self._core.genome_segments(
            PooledInput(self._encoder_out + senses.extras_count), output_count
        )
        segments.extend(
            (f"core.{name}", [encoder_genes + i for i in indices])
            for name, indices in core_segments
        )
        return segments

    def build(
        self, senses: "EntitySenses", output_count: int, genome: list[float]
    ) -> Brain:
        return SetBrain(
            senses.tuple_width,
            senses.extras_count,
            self._encoder_out,
            self._core,
            output_count,
            genome,
        )

    def build_batch(
        self,
        senses: "EntitySenses",
        output_count: int,
        genomes: list[list[float]],
    ) -> BrainBatch:
        return SetBrainBatch(
            senses.tuple_width,
            senses.extras_count,
            self._encoder_out,
            self._core,
            output_count,
            genomes,
        )


class WhiskerConvSpec(BrainSpec):
    """
    Base BrainSpec for a WhiskerConvBrain; pair with an EntitySenses
    suite using the standard [sin, cos, proximity, kind] tuple.

    Holds the retina and kernel shape and a spec for the flat core
    behind the feature map. Subclasses exist to name a core in the
    species file, as with SetSpec.
    """

    def __init__(
        self, whiskers: int, kernel: int, filters: int, core: BrainSpec
    ) -> None:
        """
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans; odd, so it centers
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param core: Spec for the flat brain behind the feature map
        :type core: BrainSpec
        :raises ValueError: On a non-odd or oversized kernel
        """
        if kernel % 2 == 0 or kernel < 1:
            raise ValueError(f"kernel must be odd and positive, got {kernel}")
        if kernel > whiskers:
            raise ValueError(
                f"kernel {kernel} cannot exceed whiskers {whiskers}"
            )
        self._whiskers = whiskers
        self._kernel = kernel
        self._filters = filters
        self._core = core

    def _check_senses(self, senses: "EntitySenses") -> None:
        """The retina reads fixed tuple positions; guard the layout."""
        if senses.tuple_width != 4:
            raise ValueError(
                "whisker convolution requires the standard 4-float "
                f"entity tuple, got width {senses.tuple_width}"
            )

    def genome_length(self, senses: "EntitySenses", output_count: int) -> int:
        self._check_senses(senses)
        return WhiskerConvBrain.genome_length(
            senses.extras_count,
            self._whiskers,
            self._kernel,
            self._filters,
            self._core,
            output_count,
        )

    def genome_segments(
        self, senses: "EntitySenses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """The shared kernel, then the core's own segments shifted."""
        self._check_senses(senses)
        kernel_genes = _kernel_gene_count(self._kernel, self._filters)
        segments = [("kernel", list(range(kernel_genes)))]
        core_segments = self._core.genome_segments(
            PooledInput(
                self._whiskers * self._filters + senses.extras_count
            ),
            output_count,
        )
        segments.extend(
            (f"core.{name}", [kernel_genes + i for i in indices])
            for name, indices in core_segments
        )
        return segments

    def build(
        self, senses: "EntitySenses", output_count: int, genome: list[float]
    ) -> Brain:
        self._check_senses(senses)
        return WhiskerConvBrain(
            senses.extras_count,
            self._whiskers,
            self._kernel,
            self._filters,
            self._core,
            output_count,
            genome,
        )

    def build_batch(
        self,
        senses: "EntitySenses",
        output_count: int,
        genomes: list[list[float]],
    ) -> BrainBatch:
        self._check_senses(senses)
        return WhiskerConvBrainBatch(
            senses.extras_count,
            self._whiskers,
            self._kernel,
            self._filters,
            self._core,
            output_count,
            genomes,
        )


class ConvBrainSpec(WhiskerConvSpec):
    """Whisker convolution with a feedforward MLP core."""

    def __init__(
        self,
        whiskers: int,
        kernel: int,
        filters: int,
        hidden: tuple[int, ...],
    ) -> None:
        """
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans; odd, so it centers
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param hidden: Core MLP hidden layer sizes
        :type hidden: tuple[int, ...]
        """
        super().__init__(whiskers, kernel, filters, MLPSpec(hidden))


class ConvRNNSpec(WhiskerConvSpec):
    """Whisker convolution with an Elman RNN core."""

    def __init__(
        self, whiskers: int, kernel: int, filters: int, hidden: int
    ) -> None:
        """
        :param whiskers: Direction cells around the circle
        :type whiskers: int
        :param kernel: Whiskers the kernel spans; odd, so it centers
        :type kernel: int
        :param filters: Number of filters (detectors)
        :type filters: int
        :param hidden: Number of recurrent hidden neurons in the core
        :type hidden: int
        """
        super().__init__(whiskers, kernel, filters, RNNSpec(hidden))


class AttentionSpec(BrainSpec):
    """
    Base BrainSpec for an AttentionBrain; pair with an EntitySenses
    suite.

    Holds the query count and key/value width, plus a spec for the
    flat core behind the pool. Subclasses exist to name a core in the
    species file, as with SetSpec.
    """

    def __init__(self, queries: int, dim: int, core: BrainSpec) -> None:
        """
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param core: Spec for the flat brain behind the pool
        :type core: BrainSpec
        """
        self._queries = queries
        self._dim = dim
        self._core = core

    def genome_length(self, senses: "EntitySenses", output_count: int) -> int:
        return AttentionBrain.genome_length(
            senses.tuple_width,
            senses.extras_count,
            self._queries,
            self._dim,
            self._core,
            output_count,
        )

    def genome_segments(
        self, senses: "EntitySenses", output_count: int
    ) -> list[tuple[str, list[int]]]:
        """Queries, key map, value map, null token, then the core."""
        counts = _attention_gene_counts(
            senses.tuple_width, self._queries, self._dim
        )
        names = ("queries", "key_map", "value_map", "null_token")
        segments = []
        offset = 0
        for name, count in zip(names, counts):
            segments.append((name, list(range(offset, offset + count))))
            offset += count
        core_segments = self._core.genome_segments(
            PooledInput(self._queries * self._dim + senses.extras_count),
            output_count,
        )
        segments.extend(
            (f"core.{name}", [offset + i for i in indices])
            for name, indices in core_segments
        )
        return segments

    def build(
        self, senses: "EntitySenses", output_count: int, genome: list[float]
    ) -> Brain:
        return AttentionBrain(
            senses.tuple_width,
            senses.extras_count,
            self._queries,
            self._dim,
            self._core,
            output_count,
            genome,
        )

    def build_batch(
        self,
        senses: "EntitySenses",
        output_count: int,
        genomes: list[list[float]],
    ) -> BrainBatch:
        return AttentionBrainBatch(
            senses.tuple_width,
            senses.extras_count,
            self._queries,
            self._dim,
            self._core,
            output_count,
            genomes,
        )


class AttnBrainSpec(AttentionSpec):
    """Attention pooling with a feedforward MLP core."""

    def __init__(
        self, queries: int, dim: int, hidden: tuple[int, ...]
    ) -> None:
        """
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param hidden: Core MLP hidden layer sizes
        :type hidden: tuple[int, ...]
        """
        super().__init__(queries, dim, MLPSpec(hidden))


class AttnRNNSpec(AttentionSpec):
    """Attention pooling with an Elman RNN core."""

    def __init__(self, queries: int, dim: int, hidden: int) -> None:
        """
        :param queries: Number of learned queries
        :type queries: int
        :param dim: Key/value width
        :type dim: int
        :param hidden: Number of recurrent hidden neurons in the core
        :type hidden: int
        """
        super().__init__(queries, dim, RNNSpec(hidden))


class SetBrainSpec(SetSpec):
    """Set-pooling brain with a feedforward MLP core."""

    def __init__(self, encoder_out: int, hidden: tuple[int, ...]) -> None:
        """
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param hidden: Core MLP hidden layer sizes
        :type hidden: tuple[int, ...]
        """
        super().__init__(encoder_out, MLPSpec(hidden))


class SetRNNSpec(SetSpec):
    """
    Set-pooling brain with an Elman RNN core.

    The pool is what the creature sees this instant; the recurrent core
    is what lets it remember. Worth the genes when the body needs state
    the senses don't report — momentum motors, for instance, where
    velocity must be inferred rather than perceived.
    """

    def __init__(self, encoder_out: int, hidden: int) -> None:
        """
        :param encoder_out: Feature lanes per entity (pool width)
        :type encoder_out: int
        :param hidden: Number of recurrent hidden neurons in the core
        :type hidden: int
        """
        super().__init__(encoder_out, RNNSpec(hidden))
