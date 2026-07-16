"""
Species: creature archetypes assembled from parts, loaded from INI.

A Species bundles a sensor suite, a motor model, a brain topology, a
mutation strategy, a crossover strategy, and a fitness policy into a
named archetype. Genome length falls out of
the combination (senses fix the input shape, motors fix the output
layer), so every species carries its own genome format — save files
are tagged with the species name to keep lineages from crossing.

Definitions live in config/species.ini (documented in
config/README.md), one section per species, loaded by load_species().
Each axis names a type from the registries below plus dotted
constructor parameters (senses.vision_range = 400). Values are
converted using the constructors' own type annotations, so a new
class with annotated parameters is INI-usable without loader changes;
unknown types, unknown parameters, and bad values all fail loudly.

An optional [DEFAULT] section supplies keys every species inherits
(sections override key-by-key). Inherited parameters that don't fit a
species' chosen type are skipped — so shared mutation tuning doesn't
poison a species that picks a different strategy — but a default that
fits no type of its axis is a typo and rejected. Keys written in a
species' own section are always validated strictly.

Classes:
    Species: Immutable bundle of senses + motors + brain + mutation

Functions:
    load_species: Parse an INI file into a name -> Species registry
"""

import configparser
import inspect
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, get_type_hints

from antsim.brain import (
    AttnBrainSpec,
    AttnRNNSpec,
    Brain,
    BrainBatch,
    BrainSpec,
    ConvBrainSpec,
    ConvRNNSpec,
    MLPSpec,
    RNNSpec,
    SetBrainSpec,
    SetRNNSpec,
)
from antsim.crossover import (
    CrossoverStrategy,
    ModularCrossover,
    SBXCrossover,
    UniformCrossover,
)
from antsim.fitness import (
    AbsorbedRate,
    FitnessPolicy,
    FoodRate,
    FoodTotal,
    Grouping,
    MeanEnergy,
    Spacing,
    Thrift,
)
from antsim.motors import DirectDrive, MomentumDrive, Motors
from antsim.mutation import (
    AnnealedMutation,
    MutationStrategy,
    SelfAdaptiveMutation,
    StaticMutation,
)
from antsim.senses import (
    EntitySenses,
    EntityVision,
    FoodCompass,
    Senses,
    SpeedAwareCompass,
    WhiskerSenses,
)

SENSE_TYPES: dict[str, type] = {
    "food_compass": FoodCompass,
    "speed_aware_compass": SpeedAwareCompass,
    "whiskers": WhiskerSenses,
    "entity_vision": EntityVision,
}

MOTOR_TYPES: dict[str, type] = {
    "direct_drive": DirectDrive,
    "momentum_drive": MomentumDrive,
}

BRAIN_TYPES: dict[str, type] = {
    "mlp": MLPSpec,
    "rnn": RNNSpec,
    "set": SetBrainSpec,
    "set_rnn": SetRNNSpec,
    "conv": ConvBrainSpec,
    "conv_rnn": ConvRNNSpec,
    "attn": AttnBrainSpec,
    "attn_rnn": AttnRNNSpec,
}

MUTATION_TYPES: dict[str, type] = {
    "static": StaticMutation,
    "annealed": AnnealedMutation,
    "self_adaptive": SelfAdaptiveMutation,
}

CROSSOVER_TYPES: dict[str, type] = {
    "uniform": UniformCrossover,
    "sbx": SBXCrossover,
    "modular": ModularCrossover,
}

FITNESS_TYPES: dict[str, type] = {
    "food_total": FoodTotal,
    "food_rate": FoodRate,
    "absorbed_rate": AbsorbedRate,
    "mean_energy": MeanEnergy,
    "thrift": Thrift,
    "grouping": Grouping,
    "spacing": Spacing,
}

# The axes a species section may configure, mapped to their registries.
_AXES: dict[str, dict[str, type]] = {
    "senses": SENSE_TYPES,
    "motors": MOTOR_TYPES,
    "brain": BRAIN_TYPES,
    "mutation": MUTATION_TYPES,
    "crossover": CROSSOVER_TYPES,
    "fitness": FITNESS_TYPES,
}


@dataclass(frozen=True)
class Species:
    """
    Immutable creature archetype.

    :ivar name: Registry key; also written into save files
    :ivar senses: Sensor suite (fixes the brain's input shape). Flat
                  suites (Senses) pair with flat brains; set suites
                  (EntitySenses) pair with SetBrainSpec.
    :ivar motors: Motor model (fixes the brain's output layer size)
    :ivar brain: Brain architecture (MLP, RNN, set-pooling, ...)
    :ivar mutation: Zero-argument factory for this species' mutation
                    strategy. A factory, not an instance: strategies
                    are stateful per lineage, so each Population
                    constructs its own. Defaults to StaticMutation.
    :ivar crossover: This species' crossover strategy. An instance,
                     not a factory: strategies are stateless, so one
                     is shared. Defaults to UniformCrossover.
    :ivar fitness: How this species' trials are scored for selection.
                   Stateless instance, like crossover. Defaults to
                   FoodTotal (the original formula).
    """

    name: str
    senses: Senses | EntitySenses
    motors: Motors
    brain: BrainSpec
    mutation: Callable[[], MutationStrategy] = StaticMutation
    crossover: CrossoverStrategy = field(default_factory=UniformCrossover)
    fitness: FitnessPolicy = field(default_factory=FoodTotal)

    @property
    def genome_length(self) -> int:
        """
        Number of floats in this species' brain genome.

        A gene-carrying mutation strategy adds its own genes on top of
        this; Population owns that full layout.
        """
        return self.brain.genome_length(self.senses, self.motors.output_count)

    @property
    def genome_segments(self) -> list[tuple[str, list[int]]]:
        """
        The brain genome's segment map (see BrainSpec.genome_segments).

        Covers the brain's genes only; Population prepends the
        mutation strategy's genes to build the full-genome map.
        """
        return self.brain.genome_segments(
            self.senses, self.motors.output_count
        )

    def build_brain(self, genome: list[float]) -> Brain:
        """
        Construct a fresh brain from a genome.

        :param genome: Flat float genome, length genome_length
        :type genome: list[float]
        :returns: A new brain instance for one creature lifetime
        :rtype: Brain
        """
        return self.brain.build(self.senses, self.motors.output_count, genome)

    def build_brains(self, genomes: list[list[float]]) -> BrainBatch:
        """
        Construct a brain batch for a whole population at once.

        :param genomes: One genome per creature, in spawn order
        :type genomes: list[list[float]]
        :returns: A batch that thinks for the whole population
        :rtype: BrainBatch
        """
        return self.brain.build_batch(
            self.senses, self.motors.output_count, genomes
        )


def _convert(raw: str, annotation: type, context: str):
    """
    Convert one INI string to a constructor parameter's annotated type.

    :param raw: The raw INI value
    :type raw: str
    :param annotation: The parameter's type annotation
    :type annotation: type
    :param context: "[section] axis.param" prefix for error messages
    :type context: str
    :returns: The converted value
    :raises ValueError: If the value doesn't parse as the annotation
    """
    try:
        if annotation is int:
            return int(raw)
        if annotation is float or annotation == (float | None):
            return float(raw)
        if annotation == tuple[int, ...]:
            return tuple(int(part) for part in raw.split(","))
    except ValueError:
        raise ValueError(f"{context}: cannot parse {raw!r} as {annotation}")
    raise ValueError(
        f"{context}: parameter type {annotation} is not INI-configurable"
    )


def _resolve_axis(
    section_name: str,
    axis: str,
    registry: dict[str, type],
    type_name: str,
    params: dict[str, str],
    lenient: frozenset[str] = frozenset(),
) -> tuple[type, dict]:
    """
    Resolve one axis of a species to (class, constructor kwargs).

    Parameter names are validated against the constructor's signature
    and values converted via its type annotations, so typos and wrong
    types are caught at load time with the section and key named.
    Callers decide whether to instantiate (senses, motors, brain) or
    keep a factory (mutation).

    :param section_name: The species section, for error messages
    :type section_name: str
    :param axis: The axis key ("senses", "motors", ...)
    :type axis: str
    :param registry: name -> class registry for this axis
    :type registry: dict[str, type]
    :param type_name: The configured type name
    :type type_name: str
    :param params: Dotted parameter keys (stripped of prefix) -> raw values
    :type params: dict[str, str]
    :param lenient: Parameter names that came from [DEFAULT] — skipped
                    rather than rejected when the chosen type doesn't
                    accept them
    :type lenient: frozenset[str]
    :returns: The resolved class and its converted kwargs
    :rtype: tuple[type, dict]
    :raises ValueError: On unknown types, parameters, or bad values
    """
    cls = registry.get(type_name)
    if cls is None:
        raise ValueError(
            f"[{section_name}] unknown {axis} type {type_name!r}; "
            f"valid: {', '.join(sorted(registry))}"
        )

    signature = inspect.signature(cls.__init__)
    hints = get_type_hints(cls.__init__)

    kwargs = {}
    for key, raw in params.items():
        if key not in signature.parameters or key == "self":
            if key in lenient:
                continue  # a [DEFAULT] param this type doesn't take
            valid = [name for name in signature.parameters if name != "self"]
            raise ValueError(
                f"[{section_name}] unknown parameter {axis}.{key}; "
                f"valid: {', '.join(valid)}"
            )
        kwargs[key] = _convert(raw, hints[key], f"[{section_name}] {axis}.{key}")

    return cls, kwargs


def _instantiate_axis(
    section_name: str,
    axis: str,
    registry: dict[str, type],
    type_name: str,
    params: dict[str, str],
    lenient: frozenset[str] = frozenset(),
):
    """
    Resolve and instantiate one axis of a species.

    :raises ValueError: On unknown types, parameters, bad values, or
                        missing required parameters
    """
    cls, kwargs = _resolve_axis(
        section_name, axis, registry, type_name, params, lenient
    )
    try:
        return cls(**kwargs)
    except TypeError as exc:
        # Most commonly a required parameter missing from the INI.
        raise ValueError(f"[{section_name}] {axis} ({type_name}): {exc}")


def _axis_params(keys: dict[str, str], axis: str) -> dict[str, str]:
    """
    Collect the dotted keys for one axis, prefix stripped.

    :param keys: A section's (or [DEFAULT]'s) key -> raw value mapping
    :type keys: dict[str, str]
    :param axis: The axis key ("senses", "motors", ...)
    :type axis: str
    :returns: Parameter name -> raw value
    :rtype: dict[str, str]
    """
    prefix = axis + "."
    return {
        key[len(prefix):]: value
        for key, value in keys.items()
        if key.startswith(prefix)
    }


def _validate_defaults(defaults: dict[str, str]) -> None:
    """
    Validate the [DEFAULT] section on its own terms.

    A default parameter can't be checked against one constructor (each
    species resolves its own types), but one that no type of its axis
    accepts is necessarily a typo and rejected here. Bare axis keys
    must name a registered type.

    :param defaults: The [DEFAULT] section's key -> raw value mapping
    :type defaults: dict[str, str]
    :raises ValueError: On unknown axes, type names, or parameters
    """
    for key, value in defaults.items():
        axis = key.split(".", 1)[0]
        if axis not in _AXES:
            raise ValueError(
                f"[DEFAULT] unknown key {key!r}; every key must be one "
                f"of {', '.join(_AXES)} or a dotted parameter of one of them"
            )
        if "." not in key:
            if value not in _AXES[axis]:
                raise ValueError(
                    f"[DEFAULT] unknown {axis} type {value!r}; "
                    f"valid: {', '.join(sorted(_AXES[axis]))}"
                )
            continue
        param = key.split(".", 1)[1]
        if not any(
            param in inspect.signature(cls.__init__).parameters
            for cls in _AXES[axis].values()
        ):
            raise ValueError(
                f"[DEFAULT] parameter {key!r} fits no {axis} type — "
                f"defaults may be skipped by types that don't take "
                f"them, but must fit at least one"
            )


# configparser's implicit DEFAULT inheritance is disabled (by pointing
# it at a section name that never exists) so [DEFAULT] arrives as an
# ordinary section and the loader controls merge and leniency itself.
_NO_IMPLICIT_DEFAULTS = "<no implicit defaults>"

DEFAULT_SECTION = "DEFAULT"


def load_species(path: str | Path = "config/species.ini") -> dict[str, Species]:
    """
    Load the species registry from an INI file.

    One section per species; each axis (senses, motors, brain, and
    optionally mutation) names a type and supplies its constructor
    parameters as dotted keys. Keys that belong to no axis are
    rejected, so typos can't silently vanish.

    An optional [DEFAULT] section supplies keys inherited by every
    species; a species' own keys override them one by one. Inherited
    parameters that the species' chosen type doesn't accept are
    skipped (see _validate_defaults for the safety net).

    :param path: The INI file to load
    :type path: str or Path
    :returns: name -> Species for every non-DEFAULT section in the file
    :rtype: dict[str, Species]
    :raises FileNotFoundError: If the file doesn't exist
    :raises ValueError: On unknown types, parameters, or bad values
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Species file not found: {path}")

    # inline_comment_prefixes lets values carry trailing annotations
    # ("mutation.rate = 0.15  # per-gene chance"); the convention for
    # disabled-but-documented keys is a leading semicolon.
    parser = configparser.ConfigParser(
        default_section=_NO_IMPLICIT_DEFAULTS,
        inline_comment_prefixes=("#",),
    )
    parser.read(path, encoding="utf-8")

    defaults: dict[str, str] = {}
    if parser.has_section(DEFAULT_SECTION):
        defaults = dict(parser[DEFAULT_SECTION])
        _validate_defaults(defaults)

    registry: dict[str, Species] = {}
    for section_name in parser.sections():
        if section_name == DEFAULT_SECTION:
            continue

        own = dict(parser[section_name])
        for key in own:
            axis = key.split(".", 1)[0]
            if axis not in _AXES:
                raise ValueError(
                    f"[{section_name}] unknown key {key!r}; every key must "
                    f"be one of {', '.join(_AXES)} or a dotted parameter "
                    f"of one of them"
                )

        merged = {**defaults, **own}
        # Dotted params inherited from [DEFAULT] (not overridden) are
        # lenient: skipped by types that don't accept them.
        inherited = set(defaults) - set(own)

        for axis in ("senses", "motors", "brain"):
            if axis not in merged:
                raise ValueError(f"[{section_name}] missing required key {axis!r}")

        def lenient_for(axis: str) -> frozenset[str]:
            prefix = axis + "."
            return frozenset(
                key[len(prefix):] for key in inherited if key.startswith(prefix)
            )

        parts = {
            axis: _instantiate_axis(
                section_name,
                axis,
                _AXES[axis],
                merged[axis],
                _axis_params(merged, axis),
                lenient_for(axis),
            )
            for axis in ("senses", "motors", "brain")
        }

        # Mutation stays a factory, not an instance: INI tuning is
        # baked in with partial so each Population still constructs
        # its own private strategy.
        if "mutation" in merged:
            mutation_cls, mutation_kwargs = _resolve_axis(
                section_name,
                "mutation",
                MUTATION_TYPES,
                merged["mutation"],
                _axis_params(merged, "mutation"),
                lenient_for("mutation"),
            )
            mutation = (
                partial(mutation_cls, **mutation_kwargs)
                if mutation_kwargs
                else mutation_cls
            )
        else:
            mutation = StaticMutation

        # Crossover strategies are stateless, so unlike mutation the
        # species holds a ready instance rather than a factory.
        if "crossover" in merged:
            crossover = _instantiate_axis(
                section_name,
                "crossover",
                CROSSOVER_TYPES,
                merged["crossover"],
                _axis_params(merged, "crossover"),
                lenient_for("crossover"),
            )
        else:
            crossover = UniformCrossover()

        # Fitness policies are stateless too.
        if "fitness" in merged:
            fitness = _instantiate_axis(
                section_name,
                "fitness",
                FITNESS_TYPES,
                merged["fitness"],
                _axis_params(merged, "fitness"),
                lenient_for("fitness"),
            )
        else:
            fitness = FoodTotal()

        registry[section_name] = Species(
            name=section_name,
            senses=parts["senses"],
            motors=parts["motors"],
            brain=parts["brain"],
            mutation=mutation,
            crossover=crossover,
            fitness=fitness,
        )

    return registry
