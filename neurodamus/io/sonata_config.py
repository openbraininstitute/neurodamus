"""Module to load configuration from a libsonata config"""

import json
import logging
import os.path
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import libsonata

from .population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)


@dataclass(frozen=True)
class ConnectionOverride:
    """A connection rule before runtime population alias resolution."""

    name: str
    source: str
    destination: str
    weight: float | None
    spont_minis: float | None = None
    synapse_configure: str | None = None
    modoverride: str | None = None
    synapse_delay_override: float | None = None
    delay: float | None = None
    neuromodulation_dtc: float | None = None
    neuromodulation_strength: float | None = None

    @classmethod
    def from_libsonata(
        cls,
        conn: libsonata._libsonata.SimulationConfig.ConnectionOverride,
    ) -> "ConnectionOverride":
        return cls(
            name=conn.name,
            source=conn.source,
            destination=conn.target,
            weight=conn.weight,
            spont_minis=conn.spont_minis,
            synapse_configure=conn.synapse_configure,
            modoverride=conn.modoverride,
            synapse_delay_override=conn.synapse_delay_override,
            delay=conn.delay,
            neuromodulation_dtc=conn.neuromodulation_dtc,
            neuromodulation_strength=conn.neuromodulation_strength,
        )


@dataclass(frozen=True)
class RunConfig:
    """Normalized SONATA run settings."""

    tstop: float
    dt: float
    base_seed: int
    spike_threshold: float
    second_order: int
    stimulus_seed: int
    ionchannel_seed: int
    minis_seed: int
    synapse_seed: int

    # Additional extended fields
    output_root: str
    config_node_sets_file: str
    target_file: str
    spikes_file: str
    spikes_sort_order: libsonata.SimulationConfig.Output.SpikesSortOrder
    simulator: libsonata.SimulationConfig.SimulatorType
    population_name: str | None
    nodeset_name: str
    compartment_sets_file: str


@dataclass(frozen=True)
class EField:
    """Dataclass for electric field definition, currently cosinusoid"""

    ex: float  # Peak amplitude of x-direction in in V/m
    ey: float  # Peak amplitude of y-direction in in V/m
    ez: float  # Peak amplitude of z-direction in in V/m
    frequency: float  # Frequency of the cosinusoid wave in Hz
    phase: float  # Phase of the cosinusoid, in radians
    duration: float  # duration of the signal, not including ramp up and ramp down in ms
    delay: float  # start time delay in ms
    ramp_up_time: float  # duration during which amplitude ramps up linearly from 0, in ms
    ramp_down_time: float  # duration during which amplitude ramps down linearly to 0, in ms


def _freeze_json(value):
    """Take an immutable snapshot of arbitrary SONATA beta feature values."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class LoadedSimulationConfig:
    """Normalized configuration data, before CLI overrides or runtime setup.

    Inputs retain their libsonata types and declaration order.
    Loading this data does not initialize NEURON.
    """

    base_path: str
    run: RunConfig
    conditions: libsonata.SimulationConfig.Conditions
    circuits: Mapping[str, NodePopulationConfig]
    projections: tuple[EdgePopulationConfig, ...]
    connections: tuple[ConnectionOverride, ...]
    stimuli: Mapping[str, libsonata.SimulationConfig.InputBase]
    reports: Mapping[str, libsonata.SimulationConfig.Report]
    modifications: tuple[libsonata.SimulationConfig.ModificationBase, ...]
    beta_features: Mapping[str, object]

    def __post_init__(self):
        # Copy the backing dictionaries so callers cannot mutate the snapshot via
        # references they retained, including when using dataclasses.replace().
        for name in ("circuits", "stimuli", "reports"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("projections", "connections", "modifications"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "beta_features", _freeze_json(self.beta_features))


def load_simulation_config(sim_config: libsonata.SimulationConfig) -> LoadedSimulationConfig:
    """Load the circuit and normalize both SONATA configurations exactly once."""
    loader = _SonataLoader(sim_config)
    circuits, projections = _classify_edges(loader.load_node_populations(), loader.iter_edges())
    return LoadedSimulationConfig(
        base_path=sim_config.base_path,
        run=loader.load_run(),
        conditions=sim_config.conditions,
        circuits=circuits,
        projections=projections,
        connections=loader.load_connection_overrides(),
        # Injection order affects numerical results. Never sort inputs like reports.
        stimuli={name: sim_config.input(name) for name in sim_config.list_input_names},
        reports=loader.load_reports(),
        modifications=sim_config.conditions.modifications(),
        beta_features=sim_config.beta_features,
    )


def _classify_edges(circuits, edges):
    """Keep the first qualifying edge per node population in SONATA order."""
    named_inner = {f"{name}__{name}__chemical": name for name in circuits}
    projections = []
    for edge in edges:
        name = named_inner.get(edge.location.population)
        if (
            name is None
            and edge.file_source == edge.file_target
            and edge.connection_type in {ConnectionTypes.Synaptic, ConnectionTypes.PointProcess}
        ):
            name = edge.file_source
        if name in circuits and circuits[name].inner_edge is None:
            circuits[name] = replace(circuits[name], inner_edge=edge)
        else:
            projections.append(edge)
    return circuits, tuple(projections)


class _SonataLoader:
    """Short-lived adapter for libsonata and the expanded network metadata."""

    def __init__(self, sim_config: libsonata.SimulationConfig):
        self._sim_conf = sim_config
        self._circuit_conf = libsonata.CircuitConfig.from_file(sim_config.network)
        self._networks = json.loads(self._circuit_conf.expanded_json)["networks"]

    def load_run(self):
        return RunConfig(
            tstop=self._sim_conf.run.tstop,
            dt=self._sim_conf.run.dt,
            base_seed=self._sim_conf.run.random_seed,
            spike_threshold=self._sim_conf.run.spike_threshold,
            second_order=int(self._sim_conf.run.integration_method),
            stimulus_seed=self._sim_conf.run.stimulus_seed,
            ionchannel_seed=self._sim_conf.run.ionchannel_seed,
            minis_seed=self._sim_conf.run.minis_seed,
            synapse_seed=self._sim_conf.run.synapse_seed,
            output_root=self._sim_conf.output.output_dir,
            config_node_sets_file=self._circuit_conf.node_sets_path,
            target_file=self._sim_conf.node_sets_file,
            spikes_file=self._sim_conf.output.spikes_file,
            spikes_sort_order=self._sim_conf.output.spikes_sort_order,
            simulator=self._sim_conf.target_simulator,
            population_name=None,
            nodeset_name=self._sim_conf.node_set,
            compartment_sets_file=self._sim_conf.compartment_sets_file,
        )

    def load_node_populations(self) -> dict[str, NodePopulationConfig]:
        """Normalize node populations in SONATA order."""
        simulation_nodeset_name = self._sim_conf.node_set or ""
        if not simulation_nodeset_name:
            logging.warning("Simulating all populations from all node files...")

        network = self._networks

        def make_circuit(nodes_file, node_pop_name, population_info):
            if not os.path.isabs(nodes_file):
                nodes_file = os.path.join(os.path.dirname(self._sim_conf.network), nodes_file)
            node_prop = self._circuit_conf.node_population_properties(node_pop_name)
            directory = node_prop.morphologies_dir
            morphology_format = "h5" if node_prop.type == "astrocyte" else "swc"
            alternatives = node_prop.alternate_morphology_formats or {}
            if "neurolucida-asc" in alternatives:
                directory, morphology_format = alternatives["neurolucida-asc"], "asc"
            elif "h5v1" in alternatives:
                directory, morphology_format = alternatives["h5v1"], "h5"
            circuit_config = NodePopulationConfig(
                location=PopulationLocation(nodes_file, node_pop_name),
                target=PopulationTarget(simulation_nodeset_name, node_pop_name),
                population_type=population_info.get("type"),
                morphologies_dir=directory,
                morphology_format=morphology_format,
                models_dir=node_prop.biophysical_neuron_models_dir,
            )
            logging.debug("Circuit config for node pop '%s': %s", node_pop_name, circuit_config)
            return circuit_config

        return {
            pop_name: make_circuit(node_file_info["nodes_file"], pop_name, pop_info)
            for node_file_info in network["nodes"]
            for pop_name, pop_info in node_file_info["populations"].items()
            if pop_info.get("type") != "vasculature"
        }

    def iter_edges(self):
        """Normalize each edge once, in SONATA file/population order."""
        projection_type_convert = {
            "chemical": ConnectionTypes.Synaptic,
            "electrical": ConnectionTypes.GapJunction,
            "synapse_astrocyte": ConnectionTypes.NeuroGlial,
            "endfoot": ConnectionTypes.GlioVascular,
            "neuromodulatory": ConnectionTypes.NeuroModulation,
            "point_process": ConnectionTypes.PointProcess,
            "Exp2Syn_synapse": ConnectionTypes.Exp2Syn,
        }

        networks = self._networks
        vasculature = [
            name
            for nodes in networks["nodes"]
            for name, info in nodes["populations"].items()
            if info.get("type") == "vasculature"
        ]
        for edge_config in networks.get("edges") or []:
            for edge_pop_name, edge_pop_config in edge_config["populations"].items():
                edge_pop = self._circuit_conf.edge_population(edge_pop_name)
                pop_type = edge_pop_config.get("type", "chemical")

                if pop_type not in projection_type_convert:
                    logging.warning("Unhandled synapse type: %s", pop_type)
                    continue

                edges_file = edge_config["edges_file"]
                if not os.path.isabs(edges_file):
                    edges_file = os.path.join(os.path.dirname(self._sim_conf.network), edges_file)

                edge_location = PopulationLocation(edges_file, edge_pop_name)

                kind = projection_type_convert[pop_type]
                source, destination = edge_pop.source, edge_pop.target
                vasculature_path = None
                if kind == ConnectionTypes.NeuroGlial:
                    source, destination = destination, source
                elif kind == ConnectionTypes.GlioVascular and vasculature:
                    assert len(vasculature) == 1
                    vasculature_path = self._circuit_conf.node_population_properties(
                        vasculature[0]
                    ).elements_path
                yield EdgePopulationConfig(
                    location=edge_location,
                    source=source,
                    destination=destination,
                    connection_type=kind,
                    file_source=edge_pop.source,
                    file_target=edge_pop.target,
                    vasculature_path=vasculature_path,
                )

    def load_connection_overrides(self):
        return [
            ConnectionOverride.from_libsonata(libsonata_conn)
            for libsonata_conn in self._sim_conf.connection_overrides()
        ]

    def load_reports(self):
        # Sorted, since libsonata lists the names as a set, which each process iterates in its own
        # order. Every rank has to see the same one: each lays out its cells' LFP electrode factors
        # in this order, for CoreNEURON to read in the order of report.conf, written by rank 0.
        return {
            name: self._sim_conf.report(name) for name in sorted(self._sim_conf.list_report_names)
        }
