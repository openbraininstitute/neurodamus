"""Loading and validating the simulation configuration, and the settings of the run"""

import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Container, Generator
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

import libsonata

from . import EngineBase
from ._shmutils import SHMUtil
from neurodamus.io.population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)
from neurodamus.utils.logging import log_verbose
from neurodamus.utils.pyutils import StrEnumBase

EXCEPTION_NODE_FILENAME = ".exception_node"
"""A file which controls which rank shows exception"""

SIMULATOR_MAP = {
    e.name: e
    for e in [
        libsonata.SimulationConfig.SimulatorType.NEURON,
        libsonata.SimulationConfig.SimulatorType.CORENEURON,
    ]
}


class LogLevel:
    ERROR_ONLY = 0
    DEFAULT = 1
    VERBOSE = 2
    DEBUG = 3


class ConfigurationError(Exception):
    """Error due to invalid settings in simulation config
    ConfigurationError should be raised by all ranks to be caught
    properly. Otherwise we might end up with deadlocks.
    For Exceptions that are raised by a single rank Exception
    should be used.
    This is due to the way Exceptions are caught from commands.py.
    """


class GlobalConfig:
    verbosity = LogLevel.DEFAULT
    debug_conn = [int(gid) for gid in os.getenv("ND_DEBUG_CONN", "").split(",") if gid]
    if debug_conn:
        verbosity = LogLevel.DEBUG

    @classmethod
    def set_mpi(cls):
        os.environ["NEURON_INIT_MPI"] = "1"


class Feature(Enum):
    Replay = 1
    SpontMinis = 2
    SynConfigure = 3
    Stimulus = 4
    LoadBalance = 5


class CellPermute(StrEnumBase):
    UNPERMUTED = 0  # cpu
    NODE_ADJACENCY = 1  # cpu/gpu

    __mapping__ = [
        ("unpermuted", UNPERMUTED),
        ("node-adjacency", NODE_ADJACENCY),
    ]
    __default__ = UNPERMUTED


class MemoryTracker(StrEnumBase):
    RSS = 0
    HEAP = 1

    __mapping__ = [
        ("rss", RSS),
        ("heap", HEAP),
    ]

    __default__ = RSS


class NoRestriction:
    """Provide container API, where `in` checks are always True"""

    def __contains__(self, _) -> bool:
        return True


@dataclass(frozen=True)
class CliOptions:
    """The run options, as given by the user."""

    cell_permute: str | None = None
    report_buffer_size: int | None = None
    # "AUTO": build, unless CoreNEURON data exists already
    build_model: bool | str = "AUTO"
    simulate_model: bool = True
    output_path: str | None = None
    keep_build: bool = False
    lb_mode: str | None = None
    modelbuilding_steps: int | None = None
    enable_coord_mapping: bool = False
    save: str | None = None
    restore: str | None = None
    enable_shm: bool = False
    model_stats: bool = False
    simulator: str | None = None
    dry_run: bool = False
    num_target_ranks: int | None = None
    keep_axon: bool = False
    coreneuron_direct_mode: bool = False
    crash_test: bool = False
    disable_reports: bool = False
    memory_tracker: str | None = None

    # Restricted Functionality support, mostly for testing
    restrict_features: Container = field(default_factory=NoRestriction)
    restrict_node_populations: Container = field(default_factory=NoRestriction)
    restrict_connectivity: int = 0  # 0: all edges, 1: only recurrent synapses, 2: none

    @classmethod
    def from_dict(cls, options: dict | None) -> "CliOptions":
        """Pick the known options; those which are unknown or None are ignored."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (options or {}).items() if k in names and v is not None})


@dataclass
class ConnectionOverride:
    """Mutable version of ``libsonata.SimulationConfig.ConnectionOverride``."""

    name: str
    source: str
    destination: str
    weight: float | None
    spont_minis: float | None = None
    synapse_configure: str | None = None
    modoverride: str | None = None
    synapse_delay_override: float | None = None
    delay: float = 0.0
    neuromodulation_dtc: float | None = None
    neuromodulation_strength: float | None = None

    @classmethod
    def from_libsonata(
        cls, conn: libsonata.SimulationConfig.ConnectionOverride
    ) -> "ConnectionOverride":
        names = {f.name for f in fields(cls)} - {"destination"}
        return cls(destination=conn.target, **{name: getattr(conn, name) for name in names})


@dataclass
class LoadedSimulationConfig:
    """What the simulation and circuit configs say, with the CLI overrides once init() is done.

    Loading this data does not initialize NEURON.
    """

    base_path: str
    simulator: libsonata.SimulationConfig.SimulatorType
    run: libsonata.SimulationConfig.Run
    conditions: libsonata.SimulationConfig.Conditions
    output_root: str
    spikes_file: str
    spikes_sort_order: libsonata.SimulationConfig.Output.SpikesSortOrder
    node_set: str | None
    node_sets_file: str
    circuit_node_sets_file: str
    compartment_sets_file: str
    circuits: dict[str, NodePopulationConfig]
    edges: list[EdgePopulationConfig]
    connections: list[ConnectionOverride]
    stimuli: dict[str, libsonata.SimulationConfig.InputBase]
    reports: dict[str, libsonata.SimulationConfig.Report]
    beta_features: dict


def load_simulation_config(sim_config: libsonata.SimulationConfig) -> LoadedSimulationConfig:
    """Load the simulation config, and the circuit config it refers to."""
    circuit = libsonata.CircuitConfig.from_file(sim_config.network)
    # libsonata returns the population names as sets, which each process iterates in its own order,
    # but every rank has to see the same one. The nodes are sorted by engine and name later on. The
    # order of the edges can affect the results: take it from the JSON, to keep that of the file.
    node_names = sorted(circuit.node_populations)
    edge_files = json.loads(circuit.expanded_json)["networks"].get("edges") or []
    edge_names = [name for file in edge_files for name in file["populations"]]
    return LoadedSimulationConfig(
        base_path=sim_config.base_path,
        simulator=sim_config.target_simulator,
        run=sim_config.run,
        conditions=sim_config.conditions,
        output_root=sim_config.output.output_dir,
        spikes_file=sim_config.output.spikes_file,
        spikes_sort_order=sim_config.output.spikes_sort_order,
        node_set=sim_config.node_set,
        node_sets_file=sim_config.node_sets_file,
        circuit_node_sets_file=circuit.node_sets_path,
        compartment_sets_file=sim_config.compartment_sets_file,
        circuits=_load_node_populations(circuit, node_names, sim_config.node_set),
        edges=list(_load_edge_populations(circuit, edge_names, node_names)),
        connections=[
            ConnectionOverride.from_libsonata(conn) for conn in sim_config.connection_overrides()
        ],
        # In the order of the config file, since the order of injection affects the results
        stimuli={name: sim_config.input(name) for name in sim_config.list_input_names},
        # Sorted, since libsonata lists the names as a set, which each process iterates in its own
        # order. Every rank has to see the same one: each lays out its cells' LFP electrode factors
        # in this order, for CoreNEURON to read in the order of report.conf, written by rank 0.
        reports={name: sim_config.report(name) for name in sorted(sim_config.list_report_names)},
        beta_features=sim_config.beta_features,
    )


def _load_node_populations(
    circuit: libsonata.CircuitConfig, names: list[str], node_set: str | None
) -> dict[str, NodePopulationConfig]:
    """Normalize every node population, except the vasculature."""
    nodeset_name = node_set or ""
    if not nodeset_name:
        logging.warning("Simulating all populations from all node files...")

    circuits = {}
    for name in names:
        properties = circuit.node_population_properties(name)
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


def _load_edge_populations(
    circuit: libsonata.CircuitConfig, names: list[str], node_names: list[str]
) -> Generator[EdgePopulationConfig, None, None]:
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
    for name in names:
        properties = circuit.edge_population_properties(name)
        connection_type = connection_types.get(properties.type)
        if connection_type is None:
            logging.warning("Unhandled synapse type: %s", properties.type)
            continue

        population = circuit.edge_population(name)
        source, destination = population.source, population.target
        if connection_type == ConnectionTypes.NeuroGlial:
            # Stored as astrocytes -> neurons, but the connections go to the astrocytes
            source, destination = destination, source

        yield EdgePopulationConfig(
            location=PopulationLocation(properties.elements_path, name),
            source=source,
            destination=destination,
            connection_type=connection_type,
            file_source=population.source,
            file_target=population.target,
            vasculature_path=(
                _vasculature_path(circuit, node_names)
                if connection_type == ConnectionTypes.GlioVascular
                else None
            ),
        )


def _vasculature_path(circuit: libsonata.CircuitConfig, node_names: list[str]) -> str | None:
    all_properties = [circuit.node_population_properties(name) for name in node_names]
    paths = [p.elements_path for p in all_properties if p.type == "vasculature"]
    assert len(paths) <= 1
    return paths[0] if paths else None


class LoadBalanceMode(Enum):
    """An enumeration, inc parser, of the load balance modes."""

    RoundRobin = 0
    WholeCell = 1
    MultiSplit = 2
    Memory = 3

    @classmethod
    def parse(cls, lb_mode):
        """Parses the load balancing mode from a string.
        Options other than WholeCell or MultiSplit are considered RR
        """
        if lb_mode is None:
            return None
        modes = {
            "rr": cls.RoundRobin,
            "roundrobin": cls.RoundRobin,
            "wholecell": cls.WholeCell,
            "loadbalance": cls.MultiSplit,
            "multisplit": cls.MultiSplit,
            "memory": cls.Memory,
        }
        lb_mode_enum = modes.get(lb_mode.lower())
        if lb_mode_enum is None:
            raise ConfigurationError("Unknown load balance mode: " + lb_mode)
        return lb_mode_enum

    class AutoBalanceModeParams:
        """Parameters for auto-selecting a load-balance mode"""

        multisplit_cpu_cell_ratio = 4  # For warning
        cell_count = 1000
        duration = 1000
        mpi_ranks = 200

    @classmethod
    def auto_select(cls, use_neuron, cell_count, duration, auto_params=AutoBalanceModeParams):
        """Simple heuristics for auto selecting load balance"""
        from ._neurodamus import MPI

        lb_mode = LoadBalanceMode.RoundRobin
        reason = ""
        if MPI.size == 1:
            lb_mode = LoadBalanceMode.RoundRobin
            reason = "Single rank - not worth using Load Balance"
        elif use_neuron and MPI.size >= auto_params.multisplit_cpu_cell_ratio * cell_count:
            logging.warning(
                "There's potentially a high number of empty ranks. "
                "To activate multi-split set --lb-mode=MultiSplit"
            )
        elif (
            cell_count > auto_params.cell_count
            and duration > auto_params.duration
            and MPI.size > auto_params.mpi_ranks
        ):
            lb_mode = LoadBalanceMode.WholeCell
            reason = "Simulation size"
        return lb_mode, reason


@dataclass
class RuntimeSettings:
    """Values derived from the configuration and options of one run, and its mutable state."""

    save: str | None = None
    restore: str | None = None
    build_model: bool = True
    modelbuilding_steps: int = 1
    loadbal_mode: LoadBalanceMode | None = None
    cell_permute: CellPermute = field(default_factory=CellPermute.default)
    memory_tracker: MemoryTracker = field(default_factory=MemoryTracker.default)
    report_buffer_size: int = 8  # in MB
    coreneuron_datadir: str | None = None
    coreneuron_direct_mode: bool = False
    delete_corenrn_data: bool = False
    has_extracellular_stimulus: bool = False
    cell_requirements: dict[str, set[str]] = field(default_factory=dict)

    # Set by SimConfig.initialize_runtime()
    rng_info: Any = None  # hoc RNGSettings
    default_neuron_dt: float = 0.025


class _SimConfig:
    """The configuration of the current run.

    ``settings`` is what the configuration files say, with the overrides from
    ``cli_options`` applied. ``runtime`` is what follows from the two.
    A process runs a single simulation: call ``init`` once.
    """

    def __init__(self):
        self._settings: LoadedSimulationConfig | None = None  # None until init()
        self.cli_options = CliOptions()
        self.runtime = RuntimeSettings()

    @property
    def is_loaded(self) -> bool:
        return self._settings is not None

    @property
    def settings(self) -> LoadedSimulationConfig:
        if self._settings is None:
            raise RuntimeError("No simulation config is loaded, call SimConfig.init() first")
        return self._settings

    @property
    def use_coreneuron(self) -> bool:
        return (
            self.is_loaded
            and self.settings.simulator == libsonata.SimulationConfig.SimulatorType.CORENEURON
        )

    @property
    def use_neuron(self) -> bool:
        return not self.use_coreneuron

    @property
    def restore_coreneuron(self) -> bool:
        return self.use_coreneuron and bool(self.runtime.restore)

    def init(self, sim_config: libsonata.SimulationConfig, cli_options: dict | None):
        """Load, resolve and validate the simulation configuration.

        This does not initialize NEURON or change simulator state: call
        ``initialize_runtime`` afterwards to apply the settings.

        Args:
            sim_config: A ``libsonata.SimulationConfig`` instance.
            cli_options: A dictionary of CLI options.
        """
        self.cli_options = CliOptions.from_dict(cli_options)
        self._settings = load_simulation_config(sim_config)

        logging.info("Initializing Simulation Configuration and Validation")
        log_verbose("CLI Options: %s", cli_options)
        log_verbose(
            "SimulationConfigDir using directory of simulation config file: %s",
            self.settings.base_path,
        )

        self._apply_overrides()
        self._validate_settings()

    def _apply_overrides(self):
        self.runtime.memory_tracker = MemoryTracker.from_string(self.cli_options.memory_tracker)
        # Apply simulator override before validation and runtime initialization.
        if self.cli_options.simulator:
            try:
                self.settings.simulator = SIMULATOR_MAP[self.cli_options.simulator]
            except KeyError as err:
                raise ValueError(
                    (
                        f"Invalid simulator '{self.cli_options.simulator.strip()}'. ",
                        f"Must be one of: {list(SIMULATOR_MAP.keys())}",
                    )
                ) from err

    def _validate_settings(self):
        """Resolve and validate settings in explicit dependency order.

        File-system checks remain here; simulator side effects run only after
        configuration validation succeeds.
        """
        for stage in (
            _loadbal_mode,
            _stimulus_params,
            _validate_simulator,
            _output_root,
            _check_save,
            _check_restore,
            _check_model_build_mode,
            _keep_coreneuron_data,
            _report_buffer_size,
            _model_building_steps,
            _spikes_sort_order,
            _coreneuron_direct_mode,
            _cell_permute,
            _extracellular_stimulation,
            _lfp_electrodes_files,
            _coreneuron_report_file_names,
        ):
            stage(self)

    def initialize_runtime(self):
        """Select runtime engines and apply the settings to NEURON/HOC.

        Requires ``init``. Initializes NEURON if that has not been done yet, and
        sets process-wide simulator state such as ``h.dt`` and mechanism globals.
        """
        from . import NeuronWrapper as Nd

        Nd.init()
        _circuits(self)
        _global_parameters(self)
        _simulator_globals(self)
        _second_order(self)
        logging.info("Initializing hoc config objects")
        self._init_hoc_config_objs()

    def build_path(self):
        """Default to <currend_dir>/build if save is None"""
        return self.runtime.save or str(Path(self.settings.base_path) / "build")

    def coreneuron_datadir_path(self, create=False):
        """Default to output_root if none is provided"""
        ans = self.runtime.coreneuron_datadir or str(Path(self.build_path()) / "coreneuron_input")
        if create:
            Path(ans).mkdir(parents=True, exist_ok=True)
        return ans

    def coreneuron_datadir_restore_path(self):
        """Default to output_root if none is provided"""
        assert self.runtime.restore, "Not restoring"
        return str(Path(self.runtime.restore) / "coreneuron_input")

    def populations_offset_restore_path(self):
        assert self.runtime.restore, "Not restoring"
        return str(Path(self.runtime.restore) / "populations_offset.dat")

    def populations_offset_save_path(self):
        """Get populations_offset path for the save folder, which is created if needed.

        Used internally for a save/restore cycle.
        """
        ans = Path(self.build_path()) / "populations_offset.dat"
        ans.parent.mkdir(parents=True, exist_ok=True)
        return str(ans)

    def populations_offset_output_path(self):
        """Get populations_offset path for the output folder, which is created if needed.

        Used for visualization.
        """
        ans = Path(self.settings.output_root) / "populations_offset.dat"
        ans.parent.mkdir(parents=True, exist_ok=True)
        return str(ans)

    def output_root_path(self):
        """Get the output_root path, which is created if needed."""
        outdir = Path(self.settings.output_root)
        outdir.mkdir(parents=True, exist_ok=True)
        return str(outdir)

    def _init_hoc_config_objs(self):
        """Init objects which parse/check configs in the hoc world"""
        from neuron import h

        parsed_run = self.settings.run

        self.runtime.rng_info = h.RNGSettings()
        rng_info_config = {
            "BaseSeed": parsed_run.random_seed,
            "IonChannelSeed": parsed_run.ionchannel_seed,
            "StimulusSeed": parsed_run.stimulus_seed,
            "MinisSeed": parsed_run.minis_seed,
            "SynapseSeed": parsed_run.synapse_seed,
        }
        self.runtime.rng_info.interpret(rng_info_config, self.use_coreneuron)

        logging.info("User-defined RNG base seed %s", parsed_run.random_seed)

    def update_connection_blocks(self, alias):
        """Convert source destination to real population names

        Args:
            alias: A dict associating alias->real_name's
        """
        from neurodamus.target_manager import TargetSpec  # avoid cyclic deps

        restrict_features = self.cli_options.restrict_features
        if Feature.SpontMinis not in restrict_features:
            logging.warning("Disabling SpontMinis (restrict_features)")
        if Feature.SynConfigure not in restrict_features:
            logging.warning("Disabling SynConfigure (restrict_features)")

        def update_item(conn, item):
            src_spec = TargetSpec(getattr(conn, item), None)
            src_spec.population = alias.get(src_spec.population, src_spec.population)
            setattr(conn, item, str(src_spec))

        for conn in self.settings.connections:
            update_item(conn, "source")
            update_item(conn, "destination")
            if Feature.SpontMinis not in restrict_features:
                conn.spont_minis = None
            if Feature.SynConfigure not in restrict_features:
                conn.synapse_configure = None


SimConfig = _SimConfig()


def _loadbal_mode(config: _SimConfig):
    cli_args = config.cli_options
    if Feature.LoadBalance not in cli_args.restrict_features:
        logging.warning("Disabled Load Balance (restrict_features)")
        config.runtime.loadbal_mode = LoadBalanceMode.RoundRobin
        return
    lb_mode_str = cli_args.lb_mode
    config.runtime.loadbal_mode = LoadBalanceMode.parse(lb_mode_str)


def _stimulus_params(config: _SimConfig):
    """Check what libsonata accepts, but Neurodamus can't simulate"""
    sonata = libsonata.SimulationConfig
    non_negatives = (
        "delay",
        "frequency",
        "ramp_down_time",
        "ramp_up_time",
        "random_seed",
        "rate",
        "width",
    )
    for name, stim in config.settings.stimuli.items():
        if isinstance(stim, sonata.Poisson):
            raise ConfigurationError(f"Stimulus {name}: unsupported module {stim.module.name}")
        if isinstance(stim, sonata.SynapseReplay) and not stim.node_set:
            raise ConfigurationError(f"Stimulus {name}: synapse_replay requires a node_set")
        for param in non_negatives:
            value = getattr(stim, param, None)
            if value is not None and value < 0:
                raise ConfigurationError(f"Stimulus {name}: {param} must not be negative")
        if isinstance(stim, sonata.SpatiallyUniformEField):
            config.runtime.has_extracellular_stimulus = True


def _circuits(config: _SimConfig):
    POPULATION_TYPE_ENGINE_MAP: dict[str | None, type[EngineBase]] = {
        "astrocyte": EngineBase.get("NGV"),
        "point_process": EngineBase.get("AllenPoint"),
        "biophysical": EngineBase.get("METype"),
    }

    circuits = config.settings.circuits
    precedence = {}
    for name, circuit_info in circuits.items():
        engine = POPULATION_TYPE_ENGINE_MAP.get(
            circuit_info.population_type, EngineBase.get("METype")
        )

        circuit_info.engine = engine
        precedence[name] = engine.CircuitPrecedence

        log_verbose("CIRCUIT %s (%s)", name, engine.__name__)
        if config.cli_options.keep_axon and engine.__name__ == "METypeEngine":
            log_verbose("Keeping axons ENABLED")
            circuit_info.detailed_axon = True

        if circuit_info.morphology_format not in {None, "asc", "swc", "h5", "hoc"}:
            raise ConfigurationError("Invalid morphology format")

    # Sort so that iteration is deterministic
    config.settings.circuits = dict(
        sorted(circuits.items(), key=lambda x: (precedence[x[0]], x[0]))
    )


def _global_parameters(config: _SimConfig):
    from neuron import h

    run_conf = config.settings.run
    conditions = config.settings.conditions

    h.celsius = conditions.celsius
    h.set_v_init(conditions.v_init)
    h.tstop = run_conf.tstop
    config.runtime.default_neuron_dt = h.dt
    h.dt = run_conf.dt
    h.steps_per_ms = 1.0 / h.dt
    log_verbose(
        "Global params: celsius: %s | v_init: %s | extracellular_calcium: %s | tstop: %s"
        " | spike_location: %s | spike_threshold: %s",
        conditions.celsius,
        conditions.v_init,
        conditions.extracellular_calcium,
        run_conf.tstop,
        conditions.spike_location.name,
        run_conf.spike_threshold,
    )


def _validate_simulator(config: _SimConfig):
    user_config = config.cli_options
    simulator = config.settings.simulator

    if simulator == libsonata.SimulationConfig.SimulatorType.NEURON and (
        user_config.build_model is False or user_config.simulate_model is False
    ):
        raise ConfigurationError(
            "Disabling model building or simulation is only compatible with CoreNEURON"
        )
    log_verbose("Simulator = %s", simulator.name)


def _simulator_globals(config: _SimConfig):
    # Import scope-level to avoid cross module dependency
    from . import NeuronWrapper as Nd

    # Randomize GABA_A rise time in GABAABHelper.hoc for ProbGABAAB_EMS synapse model
    # ProbGABAAB_EMS.mod is not mandatory for all models unless "randomize_gaba_rise_time": true
    # in the simulation config file
    if config.settings.conditions.randomize_gaba_rise_time:
        if not hasattr(Nd.h, "ProbGABAAB_EMS"):
            raise ConfigurationError(
                "Cannot enable randomize_gaba_rise_time, missing ProbGABAAB_EMS.mod"
            )
        Nd.load_hoc("GABAABHelper")
        # in GABAABHelper.hoc this is a string
        Nd.randomize_Gaba_risetime = str(config.settings.conditions.randomize_gaba_rise_time)

    # set the mechanism values
    for suffix, dict_var in config.settings.conditions.mechanisms.items():
        for name, value in dict_var.items():
            key = name + "_" + suffix
            log_verbose("GLOBAL %s = %s", key, value)
            setattr(Nd, name + "_" + suffix, value)

            if "cao_CR" in key and value != config.settings.conditions.extracellular_calcium:
                logging.warning(
                    "Value of %s (%s) is not the same as extracellular_calcium (%s)",
                    key,
                    value,
                    config.settings.conditions.extracellular_calcium,
                )


def _second_order(config: _SimConfig):
    second_order = int(config.settings.run.integration_method)
    from neuron import h

    log_verbose("SecondOrder = %g", second_order)
    h.secondorder = second_order


def _output_root(config: _SimConfig):
    """Confirm output_path exists and is usable"""
    output_path = config.settings.output_root

    if config.cli_options.output_path not in {None, output_path}:
        output_path = config.cli_options.output_path
    if output_path is None:
        raise ConfigurationError("'OutputRoot' configuration not set")
    if not Path(output_path).is_absolute():
        output_path = str(Path(config.settings.base_path) / output_path)

    log_verbose("OutputRoot = %s", output_path)
    config.settings.output_root = output_path


def _check_save(config: _SimConfig):
    cli_args = config.cli_options
    save_path = cli_args.save

    if not save_path:
        return

    if not config.use_coreneuron:
        raise ConfigurationError("Save-restore only available with CoreNeuron")

    # Handle save
    assert isinstance(save_path, str), "Save must be a string path"
    path_obj = Path(save_path)
    if not path_obj.is_absolute():
        path_obj = Path(config.settings.base_path) / path_obj

    config.runtime.save = str(path_obj)


def _check_restore(config: _SimConfig):
    restore = config.cli_options.restore
    if not restore:
        return

    if not config.use_coreneuron:
        raise ConfigurationError("Save-restore only available with CoreNeuron")

    assert isinstance(restore, str), "Restore must be a string path"
    path_obj = Path(restore)
    if not path_obj.is_absolute():
        path_obj = Path(config.settings.base_path) / path_obj

    config.runtime.restore = str(path_obj)


def _check_model_build_mode(config: _SimConfig):
    user_config = config.cli_options
    build_model = user_config.build_model

    if build_model is True:  # just create the data
        config.runtime.build_model = True
        return
    if config.use_coreneuron is False:
        if build_model is False:
            raise ConfigurationError("Skipping model build is only available with CoreNeuron")
        config.runtime.build_model = True
        return

    # CoreNeuron restore is a bit special and already had its input dir checked
    if config.runtime.restore:
        config.runtime.build_model = False
        return

    # It's a CoreNeuron run. We have to check if build_model is AUTO or OFF
    core_data_location = config.coreneuron_datadir_path()

    try:
        # Ensure that 'sim.conf' and 'files.dat' exist, and that '/dev/shm' was not used
        contents = (Path(core_data_location).parent / "sim.conf").read_text()
        core_data_exists = (
            "datpath='/dev/shm/" not in contents and Path(core_data_location, "files.dat").is_file()
        )
    except FileNotFoundError:
        core_data_exists = False

    if build_model == "AUTO":
        # If enable-shm option is given we have to rebuild the model and delete any previous files
        # in /dev/shm or gpfs
        # In any case when we start model building any data in the core_data_location_shm if it
        # exists are deleted
        if not core_data_exists:
            core_data_location_shm = SHMUtil.get_datadir_shm(core_data_location)
            data_location = (
                core_data_location_shm
                if (user_config.enable_shm and core_data_location_shm is not None)
                else core_data_location
            )
            logging.info(
                "Valid CoreNeuron input data not found in '%s'. "
                "Neurodamus will proceed to model building.",
                data_location,
            )
            build_model = True
        else:
            logging.info(
                "CoreNeuron input data found in %s. Skipping model build", core_data_location
            )
            build_model = False

    if not build_model and not core_data_exists:
        raise ConfigurationError("Model build DISABLED but no CoreNeuron data found")
    config.runtime.build_model = bool(build_model)


def _keep_coreneuron_data(config: _SimConfig):
    if config.use_coreneuron:
        keep_core_data = False
        if config.cli_options.keep_build:
            keep_core_data = True
        elif not config.cli_options.simulate_model or config.runtime.save:
            logging.warning("Keeping coreneuron data for CoreNeuron following run")
            keep_core_data = True
        config.runtime.delete_corenrn_data = not keep_core_data
    log_verbose("delete_corenrn_data = %s", config.runtime.delete_corenrn_data)


def _report_buffer_size(config: _SimConfig):
    user_config = config.cli_options
    if user_config.report_buffer_size is not None:
        report_buffer_size = int(user_config.report_buffer_size)
    else:
        return

    if config.runtime.restore is not None:
        raise ConfigurationError("--report-buffer-size cannot be used with --restore")

    assert report_buffer_size > 0, "Report buffer size must be > 0"
    config.runtime.report_buffer_size = report_buffer_size


def _model_building_steps(config: _SimConfig):
    user_config = config.cli_options
    if user_config.modelbuilding_steps is not None:
        ncycles = int(user_config.modelbuilding_steps)
    else:
        return

    assert ncycles > 0, "ModelBuildingSteps set to 0. Required value > 0"

    if not SimConfig.use_coreneuron:
        logging.warning("IGNORING ModelBuildingSteps since simulator is not CORENEURON")
        return

    logging.info("Splitting Target for multi-iteration CoreNeuron data generation")
    logging.info(" -> Cycles: %d. [src: %s]", ncycles, "CLI")
    config.runtime.modelbuilding_steps = ncycles


def _spikes_sort_order(config: _SimConfig):
    order = config.settings.spikes_sort_order
    if order not in {
        libsonata.SimulationConfig.Output.SpikesSortOrder.none,
        libsonata.SimulationConfig.Output.SpikesSortOrder.by_time,
    }:
        raise ConfigurationError(
            f"Unsupported spikes sort order {order.name}, Neurodamus supports 'none' and 'by_time'"
        )


def _coreneuron_direct_mode(config: _SimConfig):
    user_config = config.cli_options
    direct_mode = user_config.coreneuron_direct_mode
    if direct_mode:
        if config.use_neuron:
            raise ConfigurationError("--coreneuron-direct-mode is not valid for NEURON")
        if config.runtime.modelbuilding_steps > 1:
            logging.warning(
                "--coreneuron-direct-mode not valid for multi-cyle model building, "
                "continue with file mode"
            )
            direct_mode = False
        if config.runtime.save or config.runtime.restore:
            logging.warning(
                "--coreneuron-direct-mode not valid for save/restore, continue with file mode"
            )
            direct_mode = False

    if direct_mode:
        logging.info("Run CORENEURON direct mode without writing model data to disk")
    config.runtime.coreneuron_direct_mode = direct_mode


def _cell_permute(config: _SimConfig):
    user_config = config.cli_options
    if user_config.cell_permute is not None:
        config.runtime.cell_permute = CellPermute.from_string(str(user_config.cell_permute))
    if config.use_neuron and config.runtime.cell_permute != CellPermute.UNPERMUTED:
        raise ConfigurationError(
            f"Cell permutation is only available with CoreNEURON. "
            f"--cell-permute={config.runtime.cell_permute.to_string()} is invalid with NEURON."
        )


def _extracellular_stimulation(config: _SimConfig):
    if config.runtime.has_extracellular_stimulus and config.use_coreneuron:
        raise ConfigurationError(
            "Extracellular stimulation is not supported with CoreNEURON -"
            " CoreNEURON cannot simulate a model that contains the extracellular mechanism"
        )


def _lfp_electrodes_files(config: _SimConfig):
    """Validate LFP electrode files early during configuration (fail fast)."""
    if not config.use_coreneuron or config.cli_options.disable_reports:
        return
    for rep_conf in config.settings.reports.values():
        if rep_conf.enabled and rep_conf.type == libsonata.SimulationConfig.Report.Type.lfp:
            open_electrodes_file(rep_conf.electrodes_file)


def open_electrodes_file(path: str) -> dict[str, libsonata.ElectrodePopulation]:
    """Open the populations of an LFP electrodes file, which hold the factors of each node."""
    try:
        reader = libsonata.ElectrodeReader(path)
        populations = {name: reader[name] for name in reader.population_names}
    except (RuntimeError, libsonata.SonataError) as e:
        raise ConfigurationError(f"Cannot read the LFP electrodes file '{path}': {e}") from e
    if not populations:
        raise ConfigurationError(f"The LFP electrodes file '{path}' has no valid population")
    return populations


def _coreneuron_report_file_names(config: _SimConfig):
    """Refuse two reports that CoreNEURON would write to the same file.

    report.conf holds report names with whitespace replaced (see coreneuron_report_name), so
    reports writing "soma v.h5" and "soma_v.h5" would both be written to "soma_v.h5".
    """
    from .coreneuron_report_config import coreneuron_report_name  # avoid cyclic deps

    if not config.use_coreneuron or config.cli_options.disable_reports:
        return
    written_by: dict[str, str] = {}
    for name, rep_conf in config.settings.reports.items():
        if not rep_conf.enabled:
            continue
        written = coreneuron_report_name(Path(rep_conf.file_name).name)
        if written in written_by:
            raise ConfigurationError(
                f"Reports '{written_by[written]}' and '{name}' would both be written to "
                f"'{written}' by CoreNEURON, which replaces whitespace in report names with '_'"
            )
        written_by[written] = name


def get_debug_cell_gids(cli_options):
    """Parse the --dump-cell-state option from CLI.

    Supports:
    - A single integer (e.g., "2")
    - A comma-separated list of integers or ranges (e.g., "1,3-5,7")
    - A file path containing one GID per line

    Returns:
        List of GIDs as integers, or None if not provided.

    Raises:
        ConfigurationError: if the format is invalid or file doesn't exist.
    """
    value = cli_options.get("dump_cell_state") if cli_options else None
    if value is None:
        return None

    def parse_gid_token(token):
        """Parse a single token: an integer or a range (e.g., "3" or "1-4").

        Returns:
            List of integers parsed from the token.

        Raises:
            ConfigurationError: if the token is invalid.
        """
        token = token.strip()
        if re.match(r"^\d+-\d+$", token):
            start, end = map(int, token.split("-"))
            if start > end:
                raise ConfigurationError(f"Invalid range in dump-cell-state: {token}")
            return list(range(start, end + 1))
        if token.isdigit():
            return [int(token)]
        raise ConfigurationError(f"Invalid token in dump-cell-state: {token}")

    try:
        tokens = [str(value)] if isinstance(value, int) else value.split(",")
        gids = []
        for token in tokens:
            gids.extend(parse_gid_token(token))
        gids = list(dict.fromkeys(gids))  # Remove duplicates while preserving order
    except ValueError as e:
        raise ConfigurationError("Cannot parse dump-cell-state: " + value) from e
    else:
        return gids


@dataclass
class _ConnCtx:
    """Internal wrapper for a connection configuration block used during
    connection validation and override resolution.

    Each instance holds a parsed connection object (`conf`) and links to
    a previously processed overlapping block via `override`, forming a
    single-step override chain (newer → older). The `full_override` flag
    marks that the overridden block is completely covered (exact pathway
    match), which counts as overriding a weight=0 block.

    The `visited` flag is used only for debug traversal when displaying
    override chains.
    """

    conf: ConnectionOverride
    override: "_ConnCtx | None" = None
    full_override: bool | None = None
    visited: bool = False


def _get_syn_config_vars(conn_ctx: _ConnCtx, config_assignment: re.Pattern[str]) -> list[str]:
    """Return the list of synapse configuration variables from SynapseConfigure field."""
    if conn_ctx.conf.synapse_configure is not None:
        return [var for var, _ in config_assignment.findall(conn_ctx.conf.synapse_configure)]
    return []


def _get_overlapping_connection_pathway(
    base_conns: list[_ConnCtx], conn_ctx: _ConnCtx, target_manager
) -> Generator[_ConnCtx, None, None]:
    """Yield previously processed connections that overlap with conn_ctx."""
    for base_conn in reversed(base_conns):
        if target_manager.pathways_overlap(base_conn.conf, conn_ctx.conf):
            yield base_conn


def _build_override_chains(
    all_conn_blocks: list[_ConnCtx],
    processed_conn_blocks: list[_ConnCtx],
    zero_weight_conns: list[_ConnCtx],
    conn_configure_global_vars: dict[str, list[str]],
    config_assignment: re.Pattern[str],
    target_manager,
) -> None:
    """Phase 1: Process t=0 connections, build override chains and collect global variables."""
    for conn_ctx in all_conn_blocks:
        if conn_ctx.conf.delay > 0:
            continue

        for var in _get_syn_config_vars(conn_ctx, config_assignment):
            if not var.startswith("%s"):
                conn_configure_global_vars[conn_ctx.conf.name].append(var)

        if conn_ctx.conf.weight == 0:
            zero_weight_conns.append(conn_ctx)

        for overridden_conn in _get_overlapping_connection_pathway(
            processed_conn_blocks, conn_ctx, target_manager
        ):
            conn_ctx.override = overridden_conn
            if target_manager.pathways_overlap(
                conn_ctx.conf, overridden_conn.conf, equal_only=True
            ):
                overridden_conn.full_override = True
            break

        processed_conn_blocks.append(conn_ctx)


def _process_delayed_connections(
    all_conn_blocks: list[_ConnCtx], zero_weight_conns: list[_ConnCtx], target_manager
) -> None:
    """Phase 2: Process delayed connections (Delay>0) overriding t=0 weight=0 blocks."""
    for conn_ctx in all_conn_blocks:
        if conn_ctx.conf.delay == 0:
            continue
        if conn_ctx.conf.weight is None:  # A delayed block only applies a weight
            logging.warning("Connection %s has a delay but no weight: ignored", conn_ctx.conf.name)
            continue
        is_overriding = False
        for base_conn in _get_overlapping_connection_pathway(
            zero_weight_conns, conn_ctx, target_manager
        ):
            is_overriding = True
            if not base_conn.full_override:
                base_conn.full_override = target_manager.pathways_overlap(
                    conn_ctx.conf, base_conn.conf, equal_only=True
                )

        if not is_overriding:
            logging.warning(
                "Delayed connection %s is not overriding any weight=0 Connection",
                conn_ctx.conf.name,
            )


def _display_override_chains(
    processed_conn_blocks: list[_ConnCtx], config_assignment: re.Pattern[str]
) -> None:
    """Phase 3a: Display override chains for debugging purposes."""
    for conn_ctx in reversed(processed_conn_blocks):
        if conn_ctx.override and not conn_ctx.visited:
            logging.warning("Connection %s takes part in overriding chain:", conn_ctx.conf.name)
            current: _ConnCtx | None = conn_ctx
            while current:
                logging.info(
                    " -> %-6s %-60.60s Weight: %-8s SpontMinis: %-8s SynConfigure: %s",
                    "(base)" if not current.override else " ^",
                    f"{current.conf.name}  {current.conf.source} -> {current.conf.destination}",
                    current.conf.weight if current.conf.weight is not None else "-",
                    current.conf.spont_minis if current.conf.spont_minis is not None else "-",
                    ", ".join(_get_syn_config_vars(current, config_assignment)),
                )
                if current.visited:
                    break
                current.visited = True
                current = current.override


def _check_global_vars(conn_configure_global_vars: dict[str, list[str]]) -> None:
    """Phase 3b: Warn if any SynapseConfigure uses global variables."""
    if conn_configure_global_vars:
        logging.warning(
            "Global variables in SynapseConfigure. Review the following "
            "connections and move the global vars to Conditions block"
        )
        for name, vars_ in conn_configure_global_vars.items():
            logging.warning(" -> %s: %s", name, vars_)
    else:
        logging.info(" => CHECK No Global vars!")


def _check_weight0_overrides(zero_weight_conns: list[_ConnCtx]) -> None:
    """Phase 3c: Warn about weight=0 overrides that no later block overrides."""
    not_overridden_weight_0 = [
        conn_ctx for conn_ctx in zero_weight_conns if conn_ctx.full_override is None
    ]

    if not_overridden_weight_0:
        logging.warning(
            "The following connections with Weight=0 are not overridden, thus are "
            "instantiated with weight 0, or not at all if they cover a whole population:"
        )
        for conn in not_overridden_weight_0:
            logging.warning(" -> %s", conn.conf.name)
    else:
        logging.info(" => CHECK No single Weight=0 blocks!")


def check_connections_configure(config: _SimConfig, target_manager) -> None:
    """Check connection block configuration and raise warnings for:
    1. Global variables should be set in the Conditions block
    2. Connection overriding chains (t=0)
    3. Connections with Weight=0 not overridden
    4. Connections with delay > 0 without a weight, or not overriding anything
    """
    logging.info("Checking Connection Configurations")

    config_assignment = re.compile(r"(\S+)\s*\*?=\s*(\S+)")
    all_conn_blocks = [_ConnCtx(c) for c in config.settings.connections]
    processed_conn_blocks: list[_ConnCtx] = []
    zero_weight_conns: list[_ConnCtx] = []
    conn_configure_global_vars: dict[str, list[str]] = defaultdict(list)

    _build_override_chains(
        all_conn_blocks,
        processed_conn_blocks,
        zero_weight_conns,
        conn_configure_global_vars,
        config_assignment,
        target_manager,
    )
    _process_delayed_connections(all_conn_blocks, zero_weight_conns, target_manager)
    _display_override_chains(processed_conn_blocks, config_assignment)
    _check_global_vars(conn_configure_global_vars)
    _check_weight0_overrides(zero_weight_conns)


def check_cell_requirements(config: _SimConfig, target_manager) -> None:
    """Collect the node properties which the stimuli need, by population"""
    prop = "@dynamics:input_resistance"
    sonata = libsonata.SimulationConfig
    for stim in config.settings.stimuli.values():
        if stim.input_type == sonata.InputBase.InputType.conductance and isinstance(
            stim, (sonata.RelativeShotNoise, sonata.RelativeOrnsteinUhlenbeck)
        ):
            target_or_cs_name = stim.node_set or stim.compartment_set
            # NOTE: use target_manager to read the population names of hoc or NodeSet targets
            population_names = (
                target_manager.get_target(target_or_cs_name).population_names
                if stim.node_set
                else [target_manager.get_compartment_set(target_or_cs_name).population]
            )
            for population in population_names:
                config.runtime.cell_requirements.setdefault(population, set()).add(prop)
                log_verbose(f"[cell] {prop} ({population}:{target_or_cs_name})")
