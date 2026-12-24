"""Typed population settings shared by SONATA loading and runtime consumers."""

from dataclasses import dataclass, field
from enum import StrEnum


class ConnectionTypes(StrEnum):
    Synaptic = "Synaptic"
    GapJunction = "GapJunction"
    NeuroModulation = "NeuroModulation"
    NeuroGlial = "NeuroGlial"
    GlioVascular = "GlioVascular"
    PointProcess = "PointProcess"
    Exp2Syn = "Exp2Syn"


@dataclass(frozen=True)
class PopulationLocation:
    """Immutable identity of a population in a SONATA file."""

    file: str
    population: str | None


@dataclass(frozen=True)
class PopulationTarget:
    """Target selection for a population or a single build cycle."""

    nodeset_name: str | None = None
    population_name: str | None = None


@dataclass(frozen=True)
class EdgePopulationConfig:
    """An edge population with both file and runtime-oriented endpoints."""

    location: PopulationLocation
    source: str
    destination: str
    connection_type: ConnectionTypes
    file_source: str
    file_target: str
    vasculature_path: str | None = None


@dataclass(frozen=True)
class NodePopulationConfig:
    """Population settings with distinct file identity and target selection."""

    location: PopulationLocation | None = None
    target: PopulationTarget = field(default_factory=PopulationTarget)
    population_type: str | None = None
    morphologies_dir: str | None = None
    morphology_format: str | None = None
    models_dir: str | None = None
    inner_edge: EdgePopulationConfig | None = None
    detailed_axon: bool = False
    engine: type | None = None

    @property
    def name(self):
        return self.location.population if self.location else None

    @property
    def nodes_file(self):
        return self.location.file if self.location else None

    @classmethod
    def empty(cls):
        """Explicit settings for artificial cells with no backing SONATA file."""
        return cls()
