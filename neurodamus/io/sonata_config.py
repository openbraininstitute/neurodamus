"""Module to load configuration from a libsonata config"""

import json
import logging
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
    second_order: str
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
    celsius: float
    v_init: float
    extracellular_calcium: float
    spike_location: libsonata.SimulationConfig.Conditions.SpikeLocation
    compartment_sets_file: str
    enable_reports: bool | None = None  # set in node.py
    restore: str | None = None  # set in configuration.py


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
    projections: dict[str, EdgePopulationConfig]
    connections: list[ConnectionOverride]
    stimuli: list
    reports: dict
    modifications: list
    beta_features: dict


def load_simulation_config(sim_config: libsonata.SimulationConfig) -> LoadedSimulationConfig:
    """Load the circuit and normalize both SONATA configurations exactly once."""
    parser = SonataConfig(sim_config)
    return LoadedSimulationConfig(
        base_path=sim_config.base_path,
        run=parser.parsedRun,
        conditions=parser.parsedConditions,
        circuits=parser.Circuit,
        projections=parser.parsedProjections,
        connections=parser.parsedConnects,
        stimuli=parser.parsedStimuli,
        reports=parser.parsedReports,
        modifications=parser.parsedModifications,
        beta_features=parser.beta_features,
    )


class SonataConfig:
    __slots__ = (
        "_circuit_conf",  # libsonata.CircuitConfig
        "_circuits",
        "_networks",  # expanded SONATA network, only used to order the populations
        "_projections",
        "_sim_conf",  # libsonata.SimulationConfig
    )

    def __init__(self, sim_config: libsonata.SimulationConfig):
        """Initialize SonataConfig from a SimulationConfig instance.

        Args:
            sim_config: A ``libsonata.SimulationConfig`` instance.
        """
        self._sim_conf = sim_config
        self._circuit_conf = libsonata.CircuitConfig.from_file(self._sim_conf.network)
        self._networks = json.loads(self._circuit_conf.expanded_json)["networks"]
        self._circuits = self._load_node_populations()
        self._projections = self._assign_inner_edges()

    @property
    def beta_features(self):
        return self._sim_conf.beta_features

    @property
    def parsedRun(self):
        return RunConfig(
            tstop=self._sim_conf.run.tstop,
            dt=self._sim_conf.run.dt,
            base_seed=self._sim_conf.run.random_seed,
            spike_threshold=self._sim_conf.run.spike_threshold,
            second_order=self._sim_conf.run.integration_method,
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
            celsius=self._sim_conf.conditions.celsius,
            v_init=self._sim_conf.conditions.v_init,
            extracellular_calcium=self._sim_conf.conditions.extracellular_calcium,
            spike_location=self._sim_conf.conditions.spike_location,
            compartment_sets_file=self._sim_conf.compartment_sets_file,
        )

    @property
    def parsedConditions(self):
        return self._sim_conf.conditions

    def _load_node_populations(self) -> dict[str, NodePopulationConfig]:
        """Normalize every node population, except the vasculature."""
        nodeset_name = self._sim_conf.node_set or ""
        if not nodeset_name:
            logging.warning("Simulating all populations from all node files...")

        circuits = {}
        for name in self._population_names("nodes"):
            properties = self._circuit_conf.node_population_properties(name)
            if properties.type == "vasculature":
                continue

            morphologies_dir = properties.morphologies_dir
            morphology_format = "h5" if properties.type == "astrocyte" else "swc"
            alternate_formats = properties.alternate_morphology_formats or {}
            if "neurolucida-asc" in alternate_formats:
                morphologies_dir = alternate_formats["neurolucida-asc"]
                morphology_format = "asc"
            elif "h5v1" in alternate_formats:
                morphologies_dir = alternate_formats["h5v1"]
                morphology_format = "h5"

            circuits[name] = NodePopulationConfig(
                location=PopulationLocation(properties.elements_path, name),
                target=PopulationTarget(nodeset_name, name),
                population_type=properties.type,
                morphologies_dir=morphologies_dir or None,
                morphology_format=morphology_format,
                models_dir=properties.biophysical_neuron_models_dir or None,
            )
            logging.debug("Circuit config for node pop '%s': %s", name, circuits[name])
        return circuits

    def _population_names(self, kind):
        """The names of the "nodes" or "edges" populations, in the same order on every rank.

        libsonata returns them as sets, which each process iterates in its own order.
        """
        for file_config in self._networks.get(kind) or []:
            yield from file_config["populations"]

    def _load_edge_populations(self):
        """Normalize every edge population of a supported type."""
        connection_types = {
            "chemical": ConnectionTypes.Synaptic,
            "electrical": ConnectionTypes.GapJunction,
            "synapse_astrocyte": ConnectionTypes.NeuroGlial,
            "endfoot": ConnectionTypes.GlioVascular,
            "neuromodulatory": ConnectionTypes.NeuroModulation,
            "point_process": ConnectionTypes.PointProcess,
            "Exp2Syn_synapse": ConnectionTypes.Exp2Syn,
        }
        for name in self._population_names("edges"):
            properties = self._circuit_conf.edge_population_properties(name)
            connection_type = connection_types.get(properties.type)
            if connection_type is None:
                logging.warning("Unhandled synapse type: %s", properties.type)
                continue

            population = self._circuit_conf.edge_population(name)
            source, destination = population.source, population.target
            vasculature_path = None
            if connection_type == ConnectionTypes.NeuroGlial:
                # Stored as astrocytes -> neurons, but the connections go to the astrocytes
                source, destination = destination, source
            elif connection_type == ConnectionTypes.GlioVascular:
                vasculature_path = self._vasculature_path()

            yield EdgePopulationConfig(
                location=PopulationLocation(properties.elements_path, name),
                source=source,
                destination=destination,
                connection_type=connection_type,
                file_source=population.source,
                file_target=population.target,
                vasculature_path=vasculature_path,
            )

    def _vasculature_path(self):
        paths = [
            properties.elements_path
            for name in self._population_names("nodes")
            if (properties := self._circuit_conf.node_population_properties(name)).type
            == "vasculature"
        ]
        assert len(paths) <= 1
        return paths[0] if paths else None

    def _assign_inner_edges(self) -> dict[str, EdgePopulationConfig]:
        """Set the inner connectivity of the node populations, and return the other edges.

        Inner connectivity is a special kind of projection, and represents the circuit default set
        of connections. Even though nowadays we can potentially consider all connectivity as
        projections, under certain circuitry, like NGV, order matters and therefore we keep inner
        connectivity to ensure they are created in the same order, respecting engine precedence.

        Each node population gets the first edge population that qualifies.
        """
        named_inner = {f"{name}__{name}__chemical": name for name in self._circuits}
        projections = {}
        for edge in self._load_edge_populations():
            name = named_inner.get(edge.location.population)
            if (
                name is None
                and edge.file_source == edge.file_target
                and edge.connection_type in {ConnectionTypes.Synaptic, ConnectionTypes.PointProcess}
            ):
                name = edge.file_source

            circuit = self._circuits.get(name)
            if circuit is not None and circuit.inner_edge is None:
                circuit.inner_edge = edge
            else:
                key = f"{edge.location.population}__{edge.file_source}-{edge.file_target}"
                projections[key] = edge
        return projections

    @property
    def Circuit(self):
        return self._circuits

    @property
    def parsedProjections(self):
        return self._projections

    @property
    def parsedConnects(self):
        return [
            ConnectionOverride.from_libsonata(libsonata_conn)
            for libsonata_conn in self._sim_conf.connection_overrides()
        ]

    @property
    def parsedStimuli(self) -> list:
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

    @property
    def parsedReports(self):
        # Sorted, since libsonata lists the names as a set, which each process iterates in its own
        # order. Every rank has to see the same one: each lays out its cells' LFP electrode factors
        # in this order, for CoreNEURON to read in the order of report.conf, written by rank 0.
        return {
            name: self._sim_conf.report(name) for name in sorted(self._sim_conf.list_report_names)
        }

    @property
    def parsedModifications(self):
        return self._sim_conf.conditions.modifications()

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
