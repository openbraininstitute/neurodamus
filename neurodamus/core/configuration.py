"""Runtime configuration"""

import logging
import os
import re
from collections import defaultdict
from collections.abc import Generator
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from pathlib import Path

import libsonata

from . import EngineBase
from ._shmutils import SHMUtil
from .connectivity import ConnectivityPlan
from neurodamus.io.lfp_reader import LFPFileReader
from neurodamus.io.sonata_config import LoadedSimulationConfig, load_simulation_config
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
    debug_conn = os.getenv("ND_DEBUG_CONN", "")
    if debug_conn:
        debug_conn = [int(gid) for gid in debug_conn.split(",")]
        verbosity = 3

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


@dataclass(frozen=True)
class CliOptions:
    """All user-selectable options, before deriving execution settings."""

    logging_level: int = field(default_factory=lambda: GlobalConfig.verbosity)
    use_color: bool = True
    dump_cell_state: str | int | None = None
    cell_permute: str | None = None
    report_buffer_size: int | None = None
    build_model: bool | None = None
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

    @dataclass(frozen=True)
    class NoRestriction:
        """Provide container API, where `in` checks are always True"""

        def __contains__(self, _) -> bool:
            return True

    restrict_features: object = field(default_factory=NoRestriction)
    restrict_node_populations: object = field(default_factory=NoRestriction)
    restrict_connectivity: int = 0  # no restriction, 1 to disable projections, 2 to disable all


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


@dataclass(frozen=True)
class ExecutionSettings:
    """Derived execution settings, recomputed when overrides change."""

    default_neuron_dt: float = 0.025
    buffer_time: int = 25
    save: str | None = None
    restore: str | None = None
    report_buffer_size: int = 8  # MB
    cell_permute: CellPermute = field(default_factory=CellPermute.default)
    delete_corenrn_data: bool = False
    modelbuilding_steps: int = 1
    build_model: bool | None = True
    loadbal_mode: LoadBalanceMode | None = None
    memory_tracker: MemoryTracker = field(default_factory=MemoryTracker.default)
    coreneuron_direct_mode: bool = False
    has_extracellular_stimulus: bool = False


def _read_sonata_source(
    config_path_or_obj: str | os.PathLike[str] | libsonata.SimulationConfig,
) -> libsonata.SimulationConfig:
    """Read a JSON path or accept an existing libsonata configuration."""
    if isinstance(config_path_or_obj, os.PathLike):
        config_path_or_obj = os.fspath(config_path_or_obj)
    if isinstance(config_path_or_obj, str):
        if not config_path_or_obj:
            raise ConfigurationError("`config_path_or_obj` cannot be empty")
        if not config_path_or_obj.endswith(".json"):
            raise ConfigurationError(
                "Invalid configuration file format. The configuration file must be a .json file."
            )
        if not Path(config_path_or_obj).is_file():
            raise ConfigurationError("Config file not found: " + config_path_or_obj)
        return libsonata.SimulationConfig.from_file(config_path_or_obj)
    if isinstance(config_path_or_obj, libsonata.SimulationConfig):
        return config_path_or_obj
    raise ConfigurationError(
        f"Invalid config_path_or_obj type: {type(config_path_or_obj)}. "
        "Expected a file path (str) or libsonata.SimulationConfig."
    )


def read_simulation_config(source) -> "SimulationConfig":
    """Load the base snapshot, before CLI overrides and dependent validation."""
    if isinstance(source, SimulationConfig):
        return source
    parsed = _read_sonata_source(source)
    return SimulationConfig(
        settings=load_simulation_config(parsed),
        source_path=None if isinstance(source, libsonata.SimulationConfig) else str(source),
        log_file=parsed.output.log_file,
    )


def resolve_simulation_config(
    source: str | os.PathLike[str] | libsonata.SimulationConfig, options: dict | None = None
) -> "SimulationConfig":
    """Resolve and validate SONATA settings without initializing NEURON or MPI.

    The resolver reads referenced files and checks existing build artifacts, but
    creates no output or log files. Call ``config.connectivity_plan()`` to inspect
    loading order using registered engines. Plugin discovery and mechanism checks
    require runtime initialization.
    """
    return apply_cli_overrides(read_simulation_config(source), options or {})


def apply_cli_overrides(config: "SimulationConfig", overrides: dict) -> "SimulationConfig":
    """Return a new configuration, preserving omitted options and explicit false values.

    Recompute derived values from the requested options, not from the last resolved
    values (for example, AUTO build mode and direct mode depend on other options).
    """
    names = {f.name for f in fields(CliOptions)}
    changes = {k: v for k, v in overrides.items() if k in names and v is not None}
    for key in ("restrict_features", "restrict_node_populations"):
        if key in changes:
            changes[key] = frozenset(changes[key])
    options = replace(config.cli_options, **changes)
    source = config.settings
    simulator = source.run.simulator
    if options.simulator:
        try:
            simulator = SIMULATOR_MAP[options.simulator]
        except KeyError as err:
            raise ValueError(
                f"Invalid simulator '{options.simulator}'. Must be one of: {list(SIMULATOR_MAP)}"
            ) from err
    output = options.output_path if options.output_path is not None else source.run.output_root
    if output is None:
        raise ConfigurationError("'OutputRoot' configuration not set")
    run = replace(source.run, simulator=simulator, output_root=str(Path(source.base_path) / output))
    # Cycle targets, connection aliases and stimulus parameters are mutable during a run.
    settings = replace(
        source,
        run=run,
        circuits=_select_engines(source.circuits, options.keep_axon),
        connections=[replace(conn) for conn in source.connections],
        stimuli=deepcopy(source.stimuli),
        projections=list(source.projections),
        reports=dict(source.reports),
        modifications=list(source.modifications),
        beta_features=deepcopy(source.beta_features),
    )
    result = replace(config, settings=settings, cli_options=options)
    return _resolve_execution(result)


@dataclass(frozen=True)
class SimulationConfig:
    """Frozen configuration snapshot without simulator objects.

    CLI, run and execution options are immutable. Cycle targets and model-building
    payloads are mutable and copied when applying options for another run.
    """

    settings: LoadedSimulationConfig
    source_path: str | None = None
    log_file: str | None = None
    cli_options: CliOptions = field(default_factory=CliOptions)
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)

    @property
    def use_neuron(self):
        return self.settings.run.simulator == libsonata.SimulationConfig.SimulatorType.NEURON

    @property
    def use_coreneuron(self):
        return self.settings.run.simulator == libsonata.SimulationConfig.SimulatorType.CORENEURON

    @property
    def restore_coreneuron(self):
        return self.use_coreneuron and bool(self.execution.restore)

    def connectivity_plan(self, circuits=None, projections=None, *, inner_manager=None):
        """Plan with the currently registered engines; runtime plugins may extend them."""
        return ConnectivityPlan.build(
            self.settings.circuits.values() if circuits is None else circuits,
            self.settings.projections if projections is None else projections,
            self.cli_options,
            EngineBase.connection_types,
            inner_manager=inner_manager,
        )

    def build_path(self):
        """Default to the simulation directory's build folder when not saving."""
        return self.execution.save or str(Path(self.settings.base_path) / "build")

    def coreneuron_datadir_path(self, create=False):
        """CoreNEURON input directory before any runtime SHM relocation."""
        ans = str(Path(self.build_path()) / "coreneuron_input")
        if create:
            Path(ans).mkdir(parents=True, exist_ok=True)
        return ans

    def coreneuron_datadir_restore_path(self):
        """Default to output_root if none is provided"""
        return str(Path(self.execution.restore) / "coreneuron_input")

    def populations_offset_restore_path(self):
        return str(Path(self.execution.restore) / "populations_offset.dat")

    def populations_offset_save_path(self, create=False):
        """Get polulations_offset path for the save folder.

        Used internally for a save/restore cycle.

        Optional: create pathing folders if necessary
        """
        ans = Path(self.build_path()) / "populations_offset.dat"
        if create:
            ans.parent.mkdir(parents=True, exist_ok=True)
        return str(ans)

    def populations_offset_output_path(self, create=False):
        """Get polulations_offset path for the output folder.

        Used for visualization.

        Optional: create pathing folders if necessary
        """
        ans = Path(self.settings.run.output_root) / "populations_offset.dat"
        if create:
            ans.parent.mkdir(parents=True, exist_ok=True)
        return str(ans)

    def output_root_path(self, create=False):
        """Get the output_root path

        Create the folder path if required and needed
        """
        outdir = Path(self.settings.run.output_root)
        if create:
            outdir.mkdir(parents=True, exist_ok=True)
        return str(outdir)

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

    def check_connections_configure(self, target_manager):
        check_connections_configure(self, target_manager)  # top_level

    def check_cell_requirements(self, target_manager):
        _input_resistance(self, target_manager)


def _check_params(
    section_name,
    data,
    required_fields,
    numeric_fields=(),
    non_negatives=(),
    valid_values=None,
):
    """Generic function to check a dict-like data set conforms to the field prescription"""
    for param in required_fields:
        if param not in data:
            raise ConfigurationError(
                f"simulation config mandatory param not present: [{section_name}] {param}"
            )
    for param in set(numeric_fields + non_negatives):
        val = data.get(param)
        try:
            val and float(val)
        except ValueError as e:
            raise ConfigurationError(
                f"simulation config param must be numeric: [{section_name}] {param}"
            ) from e
    for param in non_negatives:
        val = data.get(param)
        if val and float(val) < 0:
            raise ConfigurationError(
                f"simulation config param must be positive: [{section_name}] {param}"
            )

    for param, valid in (valid_values or {}).items():
        val = data.get(param)
        if val and val not in valid:
            raise ConfigurationError(
                f"simulation config param value is invalid: [{section_name}] {param} = {val}"
            )


def _loadbal_mode(config: SimulationConfig):
    cli_args = config.cli_options
    if Feature.LoadBalance not in cli_args.restrict_features:
        logging.warning("Disabled Load Balance (restrict_features)")
        return LoadBalanceMode.RoundRobin
    lb_mode_str = cli_args.lb_mode
    return LoadBalanceMode.parse(lb_mode_str)


def _projection_params(config: SimulationConfig):
    for proj in config.settings.projections:
        _validate_file_extension(proj.location.file)


def _stimulus_params(config: SimulationConfig):
    required_fields = (
        "Mode",
        "Pattern",
        "Duration",
        "Delay",
    )
    numeric_fields = (
        "Dt",
        "RiseTime",
        "DecayTime",
        "AmpMean",
        "AmpVar",
        "MeanPercent",
        "SDPercent",
        "RelativeSkew",
        "AmpStart",
        "AmpEnd",
        "PercentStart",
        "PercentEnd",
        "PercentLess",
        "Mean",
        "Variance",
        "Voltage",
        "RS",
    )
    non_negatives = (
        "Duration",
        "Delay",
        "Rate",
        "Frequency",
        "Width",
        "Lambda",
        "Weight",
        "Seed",
        "RampUpTime",
        "RampDownTime",
    )
    valid_values = {
        "Mode": ("Current", "Voltage", "Conductance", "spikes", "Extracellular"),
        "Pattern": {
            "Hyperpolarizing",
            "Linear",
            "Noise",
            "Pulse",
            "RelativeLinear",
            "RelativeShotNoise",
            "SEClamp",
            "ShotNoise",
            "Sinusoidal",
            "SubThreshold",
            "SynapseReplay",
            "OrnsteinUhlenbeck",
            "AbsoluteShotNoise",
            "RelativeOrnsteinUhlenbeck",
            "SpatiallyUniformEField",
            "Replay",
        },
    }
    for stim in config.settings.stimuli:
        _check_params(
            "Stimulus " + stim["Name"],
            stim,
            required_fields,
            numeric_fields,
            non_negatives,
            valid_values,
        )
    return any(stim["Mode"] == "Extracellular" for stim in config.settings.stimuli)


def _validate_file_extension(path):
    if not path:
        return
    if path.endswith(".sonata"):
        raise ConfigurationError(
            "*.sonata files are no longer supported, please rename them to *.h5"
        )


def _validate_circuits(config: SimulationConfig):
    for circuit in config.settings.circuits.values():
        _validate_file_extension(circuit.nodes_file)
        if circuit.inner_edge:
            _validate_file_extension(circuit.inner_edge.location.file)
        if circuit.morphology_format not in {None, "asc", "swc", "h5", "hoc"}:
            raise ConfigurationError("Invalid morphology format")


def _select_engines(circuits, keep_axon):
    default = EngineBase.get("METype")
    engines = {"astrocyte": EngineBase.get("NGV"), "point_process": EngineBase.get("AllenPoint")}
    resolved = {}
    for name, circuit in circuits.items():
        engine = engines.get(circuit.population_type, default)
        resolved[name] = replace(
            circuit,
            engine=engine,
            detailed_axon=keep_axon and engine is default,
            target=replace(circuit.target),
        )
    return dict(
        sorted(resolved.items(), key=lambda item: (item[1].engine.CircuitPrecedence, item[0]))
    )


def _resolve_execution(config: SimulationConfig) -> SimulationConfig:
    options = config.cli_options
    _validate_circuits(config)
    _projection_params(config)
    _validate_simulator(config)
    execution = ExecutionSettings(
        loadbal_mode=_loadbal_mode(config),
        has_extracellular_stimulus=_stimulus_params(config),
        memory_tracker=MemoryTracker.from_string(options.memory_tracker),
        save=_checkpoint_path(config, options.save, "Save"),
        restore=_checkpoint_path(config, options.restore, "Restore"),
        build_model=options.build_model,
        modelbuilding_steps=_model_building_steps(config),
    )
    config = replace(config, execution=execution)
    execution = replace(
        execution,
        build_model=_check_model_build_mode(config),
        delete_corenrn_data=not _keep_coreneuron_data(config),
        report_buffer_size=_report_buffer_size(config),
        coreneuron_direct_mode=_coreneuron_direct_mode(config),
        cell_permute=_cell_permute(config),
    )
    config = replace(config, execution=execution)
    _spikes_sort_order(config)
    _extracellular_stimulation(config)
    _lfp_electrodes_files(config)
    _coreneuron_report_file_names(config)
    return config


def _validate_simulator(config: SimulationConfig):
    user_config = config.cli_options
    simulator = config.settings.run.simulator

    if simulator == libsonata.SimulationConfig.SimulatorType.NEURON and (
        user_config.build_model is False or user_config.simulate_model is False
    ):
        raise ConfigurationError(
            "Disabling model building or simulation is only compatible with CoreNEURON"
        )
    log_verbose("Simulator = %s", simulator.name)


def _checkpoint_path(config, path, label):
    if not path:
        return None
    if not config.use_coreneuron:
        raise ConfigurationError("Save-restore only available with CoreNeuron")
    assert isinstance(path, str), f"{label} must be a string path"
    return str(Path(config.settings.base_path) / path)


def _check_model_build_mode(config: SimulationConfig):
    user_config = config.cli_options

    if config.execution.build_model is True or config.use_neuron:
        return True
    if config.execution.restore:
        return False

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

    if config.execution.build_model in {None, "AUTO"}:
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
            return True
        logging.info("CoreNeuron input data found in %s. Skipping model build", core_data_location)
        return False

    if not config.execution.build_model and not core_data_exists:
        raise ConfigurationError("Model build DISABLED but no CoreNeuron data found")
    return False


def _keep_coreneuron_data(config: SimulationConfig):
    if config.use_coreneuron:
        keep_core_data = False
        if config.cli_options.keep_build:
            keep_core_data = True
        elif not config.cli_options.simulate_model or config.execution.save:
            logging.warning("Keeping coreneuron data for CoreNeuron following run")
            keep_core_data = True
        return keep_core_data
    return True


def _report_buffer_size(config: SimulationConfig):
    user_config = config.cli_options
    if user_config.report_buffer_size is not None:
        report_buffer_size = int(user_config.report_buffer_size)
    else:
        return config.execution.report_buffer_size

    if config.execution.restore is not None:
        raise ConfigurationError("--report-buffer-size cannot be used with --restore")

    if report_buffer_size <= 0:
        raise ConfigurationError("Report buffer size must be > 0")
    return report_buffer_size


def _model_building_steps(config: SimulationConfig):
    user_config = config.cli_options
    if user_config.modelbuilding_steps is not None:
        ncycles = int(user_config.modelbuilding_steps)
    else:
        return 1

    assert ncycles > 0, "ModelBuildingSteps set to 0. Required value > 0"

    if not config.use_coreneuron:
        logging.warning("IGNORING ModelBuildingSteps since simulator is not CORENEURON")
        return 1

    logging.info("Splitting Target for multi-iteration CoreNeuron data generation")
    logging.info(" -> Cycles: %d. [src: %s]", ncycles, "CLI")
    return ncycles


def _spikes_sort_order(config: SimulationConfig):
    order = config.settings.run.spikes_sort_order
    if order not in {
        libsonata.SimulationConfig.Output.SpikesSortOrder.none,
        libsonata.SimulationConfig.Output.SpikesSortOrder.by_time,
    }:
        raise ConfigurationError(
            f"Unsupported spikes sort order {order.name}, Neurodamus supports 'none' and 'by_time'"
        )


def _coreneuron_direct_mode(config: SimulationConfig):
    user_config = config.cli_options
    direct_mode = user_config.coreneuron_direct_mode
    if direct_mode:
        if config.use_neuron:
            raise ConfigurationError("--coreneuron-direct-mode is not valid for NEURON")
        if config.execution.modelbuilding_steps > 1:
            logging.warning(
                "--coreneuron-direct-mode not valid for multi-cyle model building, "
                "continue with file mode"
            )
            direct_mode = False
        if config.execution.save or config.execution.restore:
            logging.warning(
                "--coreneuron-direct-mode not valid for save/restore, continue with file mode"
            )
            direct_mode = False

    if direct_mode:
        logging.info("Run CORENEURON direct mode without writing model data to disk")
    return direct_mode


def _cell_permute(config: SimulationConfig):
    user_config = config.cli_options
    permute = CellPermute.from_string(user_config.cell_permute)
    if config.use_neuron and permute != CellPermute.UNPERMUTED:
        raise ConfigurationError(
            f"Cell permutation is only available with CoreNEURON. "
            f"--cell-permute={permute.to_string()} is invalid with NEURON."
        )
    return permute


def _extracellular_stimulation(config: SimulationConfig):
    if config.execution.has_extracellular_stimulus and config.use_coreneuron:
        raise ConfigurationError(
            "Extracellular stimulation is not supported with CoreNEURON -"
            " CoreNEURON cannot simulate a model that contains the extracellular mechanism"
        )


def _lfp_electrodes_files(config: SimulationConfig):
    """Validate LFP electrode files early during configuration (fail fast)."""
    if not config.use_coreneuron or config.cli_options.disable_reports:
        return
    for rep_conf in config.settings.reports.values():
        if rep_conf.enabled and rep_conf.type == libsonata.SimulationConfig.Report.Type.lfp:
            LFPFileReader.validate(rep_conf.electrodes_file)


def _coreneuron_report_file_names(config: SimulationConfig):
    """Refuse two reports that CoreNEURON would write to the same file.

    report.conf holds report names with whitespace replaced (see coreneuron_report_name), so
    reports writing "soma v.h5" and "soma_v.h5" would both be written to "soma_v.h5".
    """
    from .coreneuron_report_config import coreneuron_report_name  # avoid cyclic deps

    if not config.use_coreneuron or config.cli_options.disable_reports:
        return
    written_by = {}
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


def get_debug_cell_gids(value):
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

    conf: dict[str, str]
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
            current = conn_ctx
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


def check_connections_configure(config: SimulationConfig, target_manager) -> None:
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


def _input_resistance(config: SimulationConfig, target_manager):
    prop = "@dynamics:input_resistance"
    for stim in config.settings.stimuli:
        target_or_cs_name = stim["Target"] if "Target" in stim else stim["CompartmentSet"]
        if stim["Mode"] == "Conductance" and stim["Pattern"] in {
            "RelativeShotNoise",
            "RelativeOrnsteinUhlenbeck",
        }:
            # NOTE: use target_manager to read the population names of hoc or NodeSet targets
            population_names = (
                target_manager.get_target(target_or_cs_name).population_names
                if "Target" in stim
                else [target_manager.get_compartment_set(target_or_cs_name).population]
            )
            for population in population_names:
                target_manager.runtime.cell_requirements.setdefault(population, set()).add(prop)
                log_verbose(f"[cell] {prop} ({population}:{target_or_cs_name})")
