"""Module to load configuration from a libsonata config"""

import json
import logging
import os.path
from dataclasses import dataclass

import libsonata

from .population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)


@dataclass
class ConnectionOverride:
    """Python-side mutable version of SimulationConfig.ConnectionOverride."""

    name: str
    source: str
    destination: str
    weight: float | None
    spont_minis: float | None = None
    synapse_configure: dict | None = None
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


@dataclass
class RunConfig:
    """Python-side mutable version of SimulationConfig.Run."""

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
    enable_reports: bool | None = None  # set in node.py


@dataclass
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


@dataclass
class LoadedSimulationConfig:
    """Normalized configuration data, before CLI overrides or runtime setup.

    Population settings are typed; stimuli retain their existing runtime shape.
    Loading this data does not initialize NEURON.
    """

    base_path: str
    run: RunConfig
    conditions: libsonata.SimulationConfig.Conditions
    circuits: dict[str, NodePopulationConfig]
    projections: list[EdgePopulationConfig]
    connections: list[ConnectionOverride]
    stimuli: list
    reports: dict
    modifications: list
    beta_features: dict


def load_simulation_config(sim_config: libsonata.SimulationConfig) -> LoadedSimulationConfig:
    """Load the circuit and normalize both SONATA configurations exactly once."""
    loader = _SonataLoader(sim_config)
    circuits = loader.load_node_populations()
    return LoadedSimulationConfig(
        base_path=sim_config.base_path,
        run=loader.load_run(),
        conditions=sim_config.conditions,
        circuits=circuits,
        projections=_classify_edges(circuits, loader.iter_edges()),
        connections=loader.load_connection_overrides(),
        stimuli=loader.load_stimuli(),
        reports=loader.load_reports(),
        modifications=sim_config.conditions.modifications(),
        beta_features=sim_config.beta_features,
    )


def _classify_edges(circuits, edges):
    """Keep the first qualifying edge per node population in SONATA order."""
    named_inner = {f"{name}__{name}__chemical": circuit for name, circuit in circuits.items()}
    projections = []
    for edge in edges:
        circuit = named_inner.get(edge.location.population)
        if (
            circuit is None
            and edge.file_source == edge.file_target
            and edge.connection_type in {ConnectionTypes.Synaptic, ConnectionTypes.PointProcess}
        ):
            circuit = circuits.get(edge.file_source)
        if circuit is not None and circuit.inner_edge is None:
            circuit.inner_edge = edge
        else:
            projections.append(edge)
    return projections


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
            circuit_config = NodePopulationConfig(
                location=PopulationLocation(nodes_file, node_pop_name),
                target=PopulationTarget(simulation_nodeset_name, node_pop_name),
                population_type=population_info.get("type"),
            )
            node_prop = self._circuit_conf.node_population_properties(node_pop_name)
            circuit_config.morphologies_dir = node_prop.morphologies_dir
            circuit_config.morphology_format = "h5" if node_prop.type == "astrocyte" else "swc"
            circuit_config.models_dir = node_prop.biophysical_neuron_models_dir
            if node_prop.alternate_morphology_formats:
                if "neurolucida-asc" in node_prop.alternate_morphology_formats:
                    circuit_config.morphologies_dir = node_prop.alternate_morphology_formats[
                        "neurolucida-asc"
                    ]
                    circuit_config.morphology_format = "asc"
                elif "h5v1" in node_prop.alternate_morphology_formats:
                    circuit_config.morphologies_dir = node_prop.alternate_morphology_formats["h5v1"]
                    circuit_config.morphology_format = "h5"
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

    def load_stimuli(self) -> list:
        """Read the inputs information parsed by libsonata,
        and convert them to the internal parameters used by StimulusManager
        """
        item_translation = {
            "module": "Pattern",
            "input_type": "Mode",
            "random_seed": "Seed",
            "series_resistance": "RS",
            "node_set": "Target",
            "sd_percent": "SDPercent",
            "relative_skew": "RelativeSkew",
        }
        input_type_translation = {
            "spikes": "Current",
            "current_clamp": "Current",
            "voltage_clamp": "Voltage",
            "extracellular_stimulation": "Extracellular",
            "conductance": "Conductance",
        }
        module_translation = {"seclamp": "SEClamp", "subthreshold": "SubThreshold"}

        stimuli = []
        # TODO: loop over self._sim_conf.inputs() list after updating SONATA SPEC and libsonata API,
        # The order of stimulus injection could lead to minor difference on the results
        # so need to preserve it as in the config file
        for name in self._sim_conf.list_input_names:
            stimulus = self._translate_dict(item_translation, self._sim_conf.input(name))
            self._adapt_libsonata_fields(stimulus)
            stimulus["Pattern"] = module_translation.get(
                stimulus["Pattern"], snake_to_camel(stimulus["Pattern"])
            )
            stimulus["Mode"] = input_type_translation.get(stimulus["Mode"], stimulus["Mode"])
            stimulus["Name"] = name
            if stimulus["Pattern"] == "SpatiallyUniformEField":
                fields = [
                    EField(
                        duration=self._sim_conf.input(name).duration,
                        delay=self._sim_conf.input(name).delay,
                        ex=field.Ex,
                        ey=field.Ey,
                        ez=field.Ez,
                        frequency=field.frequency,
                        phase=field.phase,
                        ramp_up_time=self._sim_conf.input(name).ramp_up_time,
                        ramp_down_time=self._sim_conf.input(name).ramp_down_time,
                    )
                    for field in self._sim_conf.input(name).fields
                ]
                stimulus["Fields"] = fields
            stimuli.append(stimulus)

        return stimuli

    def load_reports(self):
        # Sorted, since libsonata lists the names as a set, which each process iterates in its own
        # order. Every rank has to see the same one: each lays out its cells' LFP electrode factors
        # in this order, for CoreNEURON to read in the order of report.conf, written by rank 0.
        return {
            name: self._sim_conf.report(name) for name in sorted(self._sim_conf.list_report_names)
        }

    @staticmethod
    def _adapt_libsonata_fields(rep):
        for key in rep:
            # Convert enums to its string representation
            if key in {
                "Type",
                "Sections",
                "Scaling",
                "Compartments",
                "Mode",
                "Pattern",
                "SpikeLocation",
            } and not isinstance(rep[key], str):
                rep[key] = rep[key].name
            # Convert comma separated variable names to space separated
            if key == "ReportOn":
                rep[key] = rep[key].replace(",", " ")
            # Get the int value of the enum
            elif key == "SecondOrder":
                rep[key] = int(rep[key])

    @staticmethod
    def _translate_dict(item_translation, libsonata_obj) -> dict:
        """Translate SONATA/libsonata key names (snake_case) to Neurodamus internal paramters"""
        attrs = [
            x
            for x in dir(libsonata_obj)
            if not x.startswith("__") and not callable(getattr(libsonata_obj, x))
        ]
        result = {}
        for att in attrs:
            key = item_translation.get(att, snake_to_camel(att))
            parsed_value = getattr(libsonata_obj, att)
            if parsed_value is not None:
                result[key] = parsed_value
        return result


def snake_to_camel(word):
    return "".join(x.capitalize() or "_" for x in word.split("_"))
