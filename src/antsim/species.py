"""
Species: creature archetypes assembled from parts, loaded from INI.

A Species bundles a sensor suite, a motor model, a brain topology, and
a mutation strategy into a named archetype. Genome length falls out of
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

Classes:
    Species: Immutable bundle of senses + motors + brain + mutation

Functions:
    load_species: Parse an INI file into a name -> Species registry
"""

import configparser
import inspect
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, get_type_hints

from antsim.brain import Brain, BrainSpec, MLPSpec, RNNSpec, SetBrainSpec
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
}

MUTATION_TYPES: dict[str, type] = {
    "static": StaticMutation,
    "annealed": AnnealedMutation,
    "self_adaptive": SelfAdaptiveMutation,
}

# The axes a species section may configure, mapped to their registries.
_AXES: dict[str, dict[str, type]] = {
    "senses": SENSE_TYPES,
    "motors": MOTOR_TYPES,
    "brain": BRAIN_TYPES,
    "mutation": MUTATION_TYPES,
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
    """

    name: str
    senses: Senses | EntitySenses
    motors: Motors
    brain: BrainSpec
    mutation: Callable[[], MutationStrategy] = StaticMutation

    @property
    def genome_length(self) -> int:
        """
        Number of floats in this species' brain genome.

        A gene-carrying mutation strategy adds its own genes on top of
        this; Population owns that full layout.
        """
        return self.brain.genome_length(self.senses, self.motors.output_count)

    def build_brain(self, genome: list[float]) -> Brain:
        """
        Construct a fresh brain from a genome.

        :param genome: Flat float genome, length genome_length
        :type genome: list[float]
        :returns: A new brain instance for one creature lifetime
        :rtype: Brain
        """
        return self.brain.build(self.senses, self.motors.output_count, genome)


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
):
    """
    Resolve and instantiate one axis of a species.

    :raises ValueError: On unknown types, parameters, bad values, or
                        missing required parameters
    """
    cls, kwargs = _resolve_axis(section_name, axis, registry, type_name, params)
    try:
        return cls(**kwargs)
    except TypeError as exc:
        # Most commonly a required parameter missing from the INI.
        raise ValueError(f"[{section_name}] {axis} ({type_name}): {exc}")


def _axis_params(section: configparser.SectionProxy, axis: str) -> dict[str, str]:
    """
    Collect a section's dotted keys for one axis, prefix stripped.

    :param section: The species' INI section
    :type section: configparser.SectionProxy
    :param axis: The axis key ("senses", "motors", ...)
    :type axis: str
    :returns: Parameter name -> raw value
    :rtype: dict[str, str]
    """
    prefix = axis + "."
    return {
        key[len(prefix):]: value
        for key, value in section.items()
        if key.startswith(prefix)
    }


def load_species(path: str | Path = "config/species.ini") -> dict[str, Species]:
    """
    Load the species registry from an INI file.

    One section per species; each axis (senses, motors, brain, and
    optionally mutation) names a type and supplies its constructor
    parameters as dotted keys. Keys that belong to no axis are
    rejected, so typos can't silently vanish.

    :param path: The INI file to load
    :type path: str or Path
    :returns: name -> Species for every section in the file
    :rtype: dict[str, Species]
    :raises FileNotFoundError: If the file doesn't exist
    :raises ValueError: On unknown types, parameters, or bad values
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Species file not found: {path}")

    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")

    registry: dict[str, Species] = {}
    for section_name in parser.sections():
        section = parser[section_name]

        for key in section:
            axis = key.split(".", 1)[0]
            if axis not in _AXES:
                raise ValueError(
                    f"[{section_name}] unknown key {key!r}; every key must "
                    f"be one of {', '.join(_AXES)} or a dotted parameter "
                    f"of one of them"
                )

        for axis in ("senses", "motors", "brain"):
            if axis not in section:
                raise ValueError(f"[{section_name}] missing required key {axis!r}")

        parts = {
            axis: _instantiate_axis(
                section_name,
                axis,
                _AXES[axis],
                section[axis],
                _axis_params(section, axis),
            )
            for axis in ("senses", "motors", "brain")
        }

        # Mutation stays a factory, not an instance: INI tuning is
        # baked in with partial so each Population still constructs
        # its own private strategy.
        if "mutation" in section:
            mutation_cls, mutation_kwargs = _resolve_axis(
                section_name,
                "mutation",
                MUTATION_TYPES,
                section["mutation"],
                _axis_params(section, "mutation"),
            )
            mutation = (
                partial(mutation_cls, **mutation_kwargs)
                if mutation_kwargs
                else mutation_cls
            )
        else:
            mutation = StaticMutation

        registry[section_name] = Species(
            name=section_name,
            senses=parts["senses"],
            motors=parts["motors"],
            brain=parts["brain"],
            mutation=mutation,
        )

    return registry
