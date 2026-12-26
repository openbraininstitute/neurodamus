"""Typed population settings shared by SONATA loading and runtime consumers."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurodamus.core import EngineBase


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


@dataclass
class PopulationTarget:
    """Runtime target selection, which may change between build cycles."""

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

    @property
    def is_recurrent_synaptic(self):
        """Whether these are the synapses between the cells of a single population"""
        return self.source == self.destination and self.connection_type in {
            ConnectionTypes.Synaptic,
            ConnectionTypes.PointProcess,
        }


@dataclass
class NodePopulationConfig:
    """One immutable file identity and a separate mutable runtime target."""

    location: PopulationLocation | None = None
    target: PopulationTarget = field(default_factory=PopulationTarget)
    population_type: str | None = None
    morphologies_dir: str | None = None
    morphology_format: str | None = None
    models_dir: str | None = None
    detailed_axon: bool = False
    engine: "type[EngineBase] | None" = None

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
