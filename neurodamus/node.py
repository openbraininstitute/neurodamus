# Neurodamus
# Copyright 2018 - Blue Brain Project, EPFL
from __future__ import annotations

import gc
import logging
import os
from os import path as ospath
from typing import TYPE_CHECKING

import libsonata

from .cell_distributor import LoadBalanceMode
from .circuit_builder import CircuitBuilder, CircuitManager
from .connectivity_builder import ConnectivityBuilder
from .core import (
    MPI,
    NeuronWrapper as Nd,
    SimulationProgress,
    mpi_no_errors,
    return_neuron_timings,
    run_only_rank0,
)
from .core._engine import EngineBase
from .core._shmutils import SHMUtil
from .core.configuration import (
    ConfigurationError,
    Feature,
    GlobalConfig,
    SimulationConfig,
    apply_cli_overrides,
    get_debug_cell_gids,
    read_simulation_config,
)
from .core.nodeset import PopulationNodes
from .core.simulation_runtime import SimulationRuntime
from .coreneuron_runner import CoreNeuronRunner
from .gap_junction import GapJunctionManager
from .load_balance import LoadBalancePlanner
from .modification_manager import ModificationManager
from .replay import MissingSpikesPopulationError, SpikeManager
from .report_coordinator import ReportCoordinator
from .simulation_runner import SimulationRunner
from .stimulus_manager import StimulusManager
from .target_manager import TargetManager, TargetSpec
from .utils.logging import configure_run_logging, log_stage, log_verbose
from .utils.memory import DryRunStats, free_event_queues, pool_shrink, print_mem_usage, trim_memory
from .utils.timeit import TimerManager, timeit
from neurodamus.stimulus_manager import SpatiallyUniformEField

if TYPE_CHECKING:
    from pathlib import Path


class Node:
    """The Node class is the main entity for a distributed Neurodamus execution.

    Note that this concept of a "Node" differs from both an MPI node, which
    refers to a process in a parallel computing environment, and a node in the
    circuit graph, which represents an individual element or component within
    the simulation's neural network.

    It serves as the orchestrator for the entire simulation, managing the
    parallel execution of the model and distributing the cells across different
    computational ranks. As the primary control structure, Node is responsible
    for coordinating various components involved in the simulation.

    Internally, the Node class instantiates and manages parallel structures,
    dividing the simulation workload among multiple ranks. With the introduction
    of the concept of multiple populations (also known as multi-circuit), the
    Node class takes partial responsibility for handling this logic, aided by
    the :class:`neurodamus.circuit_builder.CircuitManager` class (accessible via the
    `circuits` property), which manages the different node and edge managers.

    While many lower-level details of the Node's functionality are encapsulated
    within dedicated helper classes, the Node class still exposes an API that
    allows advanced users to control and inspect almost every major step of the
    simulation. For a standard run, users are encouraged to use the higher-level
    `Neurodamus` class instead, which simplifies some of the complexities
    handled by Node.

    The Node class exposes the following public properties:

    - `circuits`: is a :class:`neurodamus.circuit_builder.CircuitManager` object,
      responsible for managing multiple node and edge managers within the
      simulation.
    - `target_manager`: is a :class:`neurodamus.target_manager.TargetManager`
      object, responsible for managing the targets in the simulation.
    - `stimulus_manager`: is a
      :class:`neurodamus.stimulus_manager.StimulusManager` object, responsible
      for interpreting and instantiating stimulus events.
    - `elec_manager`: The electrode manager, which controls the interaction with
      simulation electrodes.
    - `reports`: A list of Neurodamus Report `hoc` objects, used to generate
      simulation reports.

    Note that, while the Node object owns and manages most of the top-level
    objects in the simulation, the management of cell and synapse objects has
    been delegated to the `Circuits` class, as these are now handled at a lower
    level.

    Technical note:

    - The properties exposed by Node are read-only, with most internal
      attributes being prefixed with an underscore (`_`). Notable internal
      attributes include:

      `self.runtime.circuits`: The SONATA circuits used by the Node
      each represents a node population.

    These details make the Node class versatile and powerful for advanced users
    who need more granular control over the simulation process.
    """

    _default_population = "All"
    """The default population name for e.g. Reports."""

    def __init__(
        self,
        config_path_or_obj: str | Path | libsonata.SimulationConfig | SimulationConfig,
        options: dict | None = None,
    ):
        """Creates a neurodamus executor

        Args:
            config_path_or_obj: Path to a SONATA simulation config JSON file,
                or a ``libsonata.SimulationConfig`` instance.
            options: A dictionary of run options typically coming from cmd line
        """
        options = options or {}

        base = read_simulation_config(config_path_or_obj)
        log_use_color = options.get("use_color", base.cli_options.use_color)
        level = options.get("logging_level", base.cli_options.logging_level)
        if level is None:
            level = GlobalConfig.verbosity
        defer_file = MPI._pc is None
        configure_run_logging(level, base.log_file, MPI, log_use_color)
        self.config = apply_cli_overrides(base, options)
        self.runtime = SimulationRuntime(self.config)
        self.runtime.initialize()
        if defer_file:
            configure_run_logging(level, base.log_file, MPI, log_use_color)
        self._pc = self.runtime.pc
        self._spike_vecs = []
        self._spike_populations = []
        self._sonatareport_helper = None

        run = self.config.settings.run
        self._target_manager = TargetManager(self.runtime)
        self._target_spec = TargetSpec(run.nodeset_name, run.population_name)
        if self.config.use_neuron or self.config.execution.coreneuron_direct_mode:
            self._sonatareport_helper = Nd.SonataReportHelper(Nd.dt, True)  # ruff: ignore[boolean-positional-value-in-call]
        self._dump_cell_state_gids = get_debug_cell_gids(self.config.cli_options.dump_cell_state)
        self._runner = SimulationRunner(
            self.runtime, self._sonatareport_helper, self._dump_cell_state_gids
        )
        self._core = CoreNeuronRunner(
            self.runtime, self._target_manager, self._dump_cell_state_gids
        )
        self._is_ngv_run = any(
            c.engine.__name__ == "NGVEngine" for c in self.runtime.circuits.values() if c.engine
        )
        self._cycle_i = 0
        self._n_cycles = 1
        self._dry_run_stats = None

        self._reset()

    @property
    def core_config(self):
        return self.runtime.core_config

    def _reset(self):
        """Resets internal state for a new simulation cycle.

        Retain this run's configuration while replacing the cycle's managers.
        """
        self._circuits = CircuitManager(self.runtime)
        self._connectivity = ConnectivityBuilder(self._circuits, self._target_manager, self.runtime)
        self._stim_list = None
        self._cells = CircuitBuilder(self.runtime, self._circuits, self._target_manager)
        self._balance = LoadBalancePlanner(self._cells, self._connectivity)
        self._reports = ReportCoordinator(
            self.runtime, self._circuits, self._target_manager, self._sonatareport_helper
        )
        self._stim_manager = None
        self._sim_ready = False
        # flag to mark what we already dumped
        self._runner.last_dump_time = None

        self._bbss = Nd.BBSaveState()

        # Register the global target and cell manager
        self._target_manager.register_target(self._circuits.global_target)
        self._target_manager.register_cell_manager(self._circuits.global_manager)

    # public 'read-only' properties - object modification on user responsibility
    circuits = property(lambda self: self._circuits)
    target_manager = property(lambda self: self._target_manager)
    stim_manager = property(lambda self: self._stim_manager)
    stims = property(lambda self: self._stim_list)
    reports = property(lambda self: self._reports.reports)

    def all_circuits(self):
        yield from self.runtime.circuits.values()

    # -
    def load_targets(self):
        """Initialize targets. Nodesets are loaded on demand."""
        for circuit in self.all_circuits():
            log_verbose("Loading targets for circuit %s", circuit.name or "(default)")
            self._target_manager.load_targets(circuit)

    # -
    @mpi_no_errors
    @timeit(name="Compute LB")
    def compute_load_balance(self):
        allocation = self._balance.compute(self._cycle_i)
        if self._balance.stats is not None:
            self._dry_run_stats = self._balance.stats
        if self._balance.needs_reset:
            Nd.t = 0.0
            self.clear_model()
        return allocation

    def create_cells(self, load_balance=None):
        self._cells.create_cells(load_balance, self._cycle_i, self._dry_run_stats)

    # -
    @mpi_no_errors
    @timeit(name="Synapse creation")
    def create_synapses(self):
        """Create synapses among the cells, handling connections that appear in the config file"""
        log_stage("LOADING CIRCUIT CONNECTIVITY")
        plan = self.config.connectivity_plan(circuits=self.all_circuits())
        self._connectivity.build(
            plan, load_offsets=self._is_ngv_run, dry_run_stats=self._dry_run_stats
        )
        if self.config.cli_options.dry_run:
            self.syn_total_memory = self._dry_run_stats.collect_display_syn_counts()

    @mpi_no_errors
    @timeit(name="Enable Stimulus")
    def enable_stimulus(self):
        """Iterate over any stimulus defined in the config file given to the simulation
        and instantiate them.
        This passes the raw text in field/value pairs to a StimulusManager object to interpret the
        text and instantiate an actual stimulus object.
        """
        if Feature.Stimulus not in self.config.cli_options.restrict_features:
            logging.warning("Skipped Stimulus (restrict_features)")
            return

        log_stage("Stimulus Apply.")

        # for each stimulus defined in the config file, request the StimulusManager to
        # instantiate
        self._stim_manager = StimulusManager(self._target_manager)

        for name, stim in self.config.settings.stimuli.items():
            if isinstance(stim, libsonata.SimulationConfig.SynapseReplay):
                continue  # Handled by enable_replay
            target_spec = TargetSpec(stim.node_set, None)
            logging.info(" * [STIM] %s (%s): -> %s", name, stim.module.name, target_spec)
            self._stim_manager.interpret(target_spec, stim)

        if self.config.execution.has_extracellular_stimulus:
            logging.info("Inject extracellular stimuli")
            SpatiallyUniformEField.apply_all_stimuli(self._target_manager._cell_manager)

    # -
    @mpi_no_errors
    def enable_replay(self):
        """Activate replay according to config file. Call before connManager.finalize"""
        if Feature.Replay not in self.config.cli_options.restrict_features:
            logging.warning("Skipped Replay (restrict_features)")
            return

        log_stage("Handling Replay")

        if self.config.use_coreneuron and bool(self._core.replay_file):
            logging.info(" -> [REPLAY] Reusing stim file from previous cycle")
            return

        for name, stim in self.config.settings.stimuli.items():
            if isinstance(stim, libsonata.SimulationConfig.SynapseReplay):
                logging.info(
                    " * [SYN REPLAY] %s -> %s (delay: %d)", name, stim.node_set, stim.delay
                )
                self._enable_replay(stim)

    def _enable_replay(self, stim: libsonata.SimulationConfig.SynapseReplay):
        ptype_cls = EngineBase.connection_types[None]
        # SONATA replay discovers source populations from the spike file.
        src_target = self.target_manager.get_target(None)
        dst_target = self.target_manager.get_target(stim.node_set)

        if self.config.restore_coreneuron:
            pop_offsets, alias_pop, _virtual_pop_offsets = self._circuits.read_population_offsets()

        for src_pop in src_target.population_names:
            try:
                log_verbose("Loading replay spikes for population '%s'", src_pop)
                spike_manager = SpikeManager(stim.spike_file, 0.0, src_pop)  # Disposable
            except MissingSpikesPopulationError:
                logging.info("  > No replay for src population: '%s'", src_pop)
                continue

            for dst_pop in dst_target.population_names:
                src_pop_str, dst_pop_str = src_pop or "(base)", dst_pop or "(base)"

                if self.config.restore_coreneuron:  # Node and Edges managers not initialized
                    src_pop_offset = (
                        pop_offsets[src_pop]
                        if src_pop in pop_offsets
                        else pop_offsets[alias_pop[src_pop]]
                    )
                else:
                    conn_manager = self._circuits.get_edge_manager(src_pop, dst_pop, ptype_cls)
                    if not conn_manager and self.config.cli_options.restrict_connectivity >= 1:
                        continue
                    assert conn_manager, f"Missing edge manager for {src_pop_str} -> {dst_pop_str}"
                    src_pop_offset = conn_manager.src_pop_offset

                logging.info(
                    "=> Population pathway %s -> %s. Source offset: %d",
                    src_pop_str,
                    dst_pop_str,
                    src_pop_offset,
                )
                conn_manager.replay(spike_manager, None, stim.node_set, stim.delay)

    # -
    @mpi_no_errors
    @timeit(name="Enable Modifications")
    def enable_modifications(self):
        """Iterate over any Modification blocks read from the config file and apply them to the
        network. The steps needed are more complex than NeuronConfigures, so the user should not be
        expected to write the hoc directly, but rather access a library of already available mods.
        """
        # mod_mananger gets destroyed when function returns (not required)
        # mod_manager = Nd.ModificationManager(self._target_manager.hoc)
        log_stage("Enabling modifications...")

        mod_manager = ModificationManager(self._target_manager)
        for mod_info in self.config.settings.modifications:
            mod_manager.interpret(mod_info)

    def enable_reports(self):
        self._reports.enable_reports()

    @mpi_no_errors
    def sim_init(self, corenrn_gen=None, **sim_opts):
        """Finalize the model and prepare to run simulation.

        After finalizing the model, will eventually write coreneuron config
        and initialize the neuron simulation if applicable.

        Args:
            corenrn_gen: Whether to generate coreneuron config. Default: None (if required)
            sim_opts - override _finalize_model options. E.g. spike_compress
        """
        if self._sim_ready:
            return self._pc

        if not len(self._circuits.all_node_managers()):
            raise RuntimeError("No CellDistributor was initialized. Please create a circuit.")

        self._finalize_model(**sim_opts)

        if corenrn_gen is None:
            corenrn_gen = self.config.use_coreneuron
        if corenrn_gen:
            self._core.configure_datadir(self._cycle_i, self._n_cycles)
            self._core.write_sim_config(self._circuits)

        if self.config.use_neuron or self.config.execution.coreneuron_direct_mode:
            self._sim_init_neuron()

        assert not (self.config.use_neuron and self.config.use_coreneuron)
        if self.config.use_neuron:
            self._runner.dump_cell_states()

        self._sim_ready = True
        return self._pc

    # -
    @mpi_no_errors
    @timeit(name="Model Finalized")
    def _finalize_model(self, spike_compress=3):
        """Set up simulation run parameters and initialization.

        Handles setup_transfer, spike_compress, _record_spikes, stdinit, timeout
        Args:
            spike_compress: The spike_compress() parameters (tuple or int)
        """
        logging.info("Preparing to run simulation...")
        for mgr in self._circuits.all_node_managers():
            mgr.pre_stdinit()

        is_save_state = self.config.execution.save or self.config.execution.restore
        self._pc.setup_transfer()

        if spike_compress and not is_save_state and not self._is_ngv_run:
            # multisend 13 is combination of multisend(1) + two_phase(8) + two_intervals(4)
            # to activate set spike_compress=(0, 0, 13)
            if self.config.execution.loadbal_mode == LoadBalanceMode.Memory:
                logging.info("Disabling spike compression for Memory Load Balance")
                spike_compress = False
            if not isinstance(spike_compress, tuple):
                spike_compress = (spike_compress, 1, 0)
            self._pc.spike_compress(*spike_compress)

        # LFP calculation requires WholeCell balancing and extracellular mechanism.
        # This is incompatible with efficient caching atm AND Incompatible with
        # mcd & Glut
        if not self._is_ngv_run:
            Nd.cvode.cache_efficient(1)
        self._pc.set_maxstep(4)
        with timeit(name="stdinit"):
            Nd.stdinit()

    # -
    def _sim_init_neuron(self):
        # === Neuron specific init ===
        restore_path = self.config.execution.restore

        # create a spike_id vector which stores the pairs for spikes and timings for
        # every engine
        for cell_manager in self._circuits.all_node_managers():
            if cell_manager.population_name is not None:
                self._spike_populations.append(
                    (cell_manager.population_name, cell_manager.local_nodes.offset)
                )
                self._spike_vecs.append(cell_manager.record_spikes() or (Nd.Vector(), Nd.Vector()))

        self._pc.timeout(200)  # increase by 10x

        if restore_path:
            with timeit(name="restoretime"):
                logging.info("Restoring state...")
                self._stim_manager.saveStatePreparation(self._bbss)
                self._bbss.vector_play_init()
                self._restart_events()  # On restore the event queue is cleared
                return  # Upon restore sim is ready

    # -
    def _restart_events(self):
        logging.info("Restarting connections events (Replay and Spont Minis)")
        for syn_manager in self._circuits.all_synapse_managers():
            syn_manager.restart_events()

    def run_all(self):
        """Run the whole simulation according to the simulation config file"""
        if not self._sim_ready:
            self.sim_init()

        timings = None
        if self.config.use_neuron:
            timings = self._run_neuron()
        if self.config.use_coreneuron:
            print_mem_usage()
            if not self.config.execution.coreneuron_direct_mode:
                self.clear_model(avoid_clearing_queues=False)
            self._run_coreneuron()
        if self.config.use_neuron or self.config.execution.coreneuron_direct_mode:
            self._runner.sonata_spikes(self._spike_populations, self._spike_vecs)
        return timings

    # -
    @return_neuron_timings
    def _run_neuron(self):
        if MPI.rank == 0:
            _ = SimulationProgress()
        self.solve()
        logging.info("Simulation finished.")

    def _run_coreneuron(self):
        self._core.run()
        self._reports.rename_coreneuron_files()

    @timeit(name="savetime")
    def _save_state(self):
        logging.info("Saving State... (t=%f)", self.config.settings.run.tstop)
        MPI.barrier()
        self._stim_manager.saveStatePreparation(self._bbss)
        log_verbose("SaveState Initialization Done")
        log_verbose("Clearing model prior to final save")
        self._sonatareport_helper.flush()
        self.clear_model()
        logging.info(" => Save done successfully")

    @mpi_no_errors
    @timeit(name="psolve")
    def solve(self, tstop=None):
        """Call solver with a given stop time (default: whole interval).
        Be sure to have sim_init()'d the simulation beforehand
        """
        if not self._sim_ready:
            raise ConfigurationError("Initialize simulation first")

        self._runner.solve(tstop, self._save_state)

    @mpi_no_errors
    def clear_model(self, avoid_creating_objs=False, avoid_clearing_queues=True):
        """Clears appropriate lists and other stored references.
        For use with intrinsic load balancing. After creating and evaluating the network using
        round robin distribution, we want to clear the cells and synapses in order to have a
        clean slate on which to instantiate the balanced cells.
        """
        logging.info("Clearing model")
        self._pc.gid_clear()
        self._target_manager.clear_simulation_data()

        if not avoid_creating_objs and self.config.use_neuron and self._sonatareport_helper:
            self._sonatareport_helper.clear()

        # Reset vars
        self._reset()

        # Clear BBSaveState
        self._bbss.ignore()

        # Shrink ArrayPools holding mechanism's data in NEURON
        pool_shrink()

        # Free event queues in NEURON
        if not avoid_clearing_queues:
            free_event_queues()

        # Garbage collect all Python objects without references
        gc.collect()

        # Finally call malloc_trim to return all the freed pages back to the OS
        trim_memory()
        print_mem_usage()

    def cleanup(self):
        """Have the compute nodes wrap up tasks before exiting."""
        # MemUsage constructor will do MPI communications
        print_mem_usage()

        # Coreneuron runs clear the model before starting
        if not self.config.use_coreneuron or self.config.cli_options.simulate_model is False:
            self.clear_model(avoid_creating_objs=True)

        if (
            self.config.execution.delete_corenrn_data
            and not self.config.execution.save
            and not self.config.cli_options.dry_run
        ):
            with timeit(name="Delete corenrn data"):
                self._core.cleanup()
                MPI.barrier()


class Neurodamus(Node):
    """A high level interface to Neurodamus"""

    def __init__(
        self,
        config_path_or_obj: str | Path | libsonata.SimulationConfig | SimulationConfig,
        logging_level=None,
        **user_opts,
    ):
        """Creates and initializes a neurodamus run node

        As part of Initiazation it calls:
         * load_targets
         * compute_load_balance
         * Build the circuit (cells, synapses, GJs)
         * Add stimulus & replays
         * Activate reports if requested

        Args:
            config_path_or_obj: Path to a SONATA simulation config JSON file,
                or a ``libsonata.SimulationConfig`` instance.
            logging_level: (int) Redefine the global logging level.
                0 - Only warnings / errors
                1 - Info messages (default)
                2 - Verbose
                3 - Debug messages
            user_opts: Options to Neurodamus overriding the simulation config file
        """
        if logging_level is not None:
            user_opts["logging_level"] = logging_level

        Node.__init__(self, config_path_or_obj, user_opts)

        if self.config.cli_options.dry_run:
            if self._is_ngv_run:
                raise Exception("Dry run not available for ngv circuit")
            self._dry_run_stats = DryRunStats()
            self._dry_run_stats.try_import_cell_memory_usage()
            if not self._dry_run_stats.cell_memory_usage.preloaded:
                self.load_targets()
                self.create_cells()
                self.create_synapses()
            return

        if self.config.restore_coreneuron:
            self._coreneuron_restore()
        elif self.config.execution.build_model:
            self._instantiate_simulation()

        # Remove .SUCCESS file if exists
        path = self.config.source_path
        self._success_file = path + ".SUCCESS" if path else None
        if self._success_file:
            self._remove_file(self._success_file)

    # -
    def _build_single_model(self):
        """Construct the model for a single cycle.

        This process includes:
        - Computing load balance across ranks.
        - Building the circuit by creating cells and applying configurations.
        - Establishing synaptic connections.
        - Enabling replay mechanisms if applicable.
        """
        log_stage("================ CALCULATING LOAD BALANCE ================")
        load_bal = self.compute_load_balance()
        print_mem_usage()

        log_stage("==================== BUILDING CIRCUIT ====================")
        self.create_cells(load_bal)
        print_mem_usage()

        # Create connections
        self.create_synapses()
        print_mem_usage()

        log_stage("================ INSTANTIATING SIMULATION ================")
        # Apply replay
        self.enable_replay()
        print_mem_usage()

        self.init()

    # -
    def init(self):
        """Explicitly initialize, allowing users to make last changes before simulation"""
        if self._sim_ready:
            logging.warning("Simulation already initialized. Skip second init")
            return

        log_stage("Creating connections in the simulator")
        base_seed = self.config.settings.run.base_seed  # base seed for synapse RNG
        for syn_manager in self._circuits.all_synapse_managers():
            syn_manager.finalize(base_seed)
        print_mem_usage()

        self.enable_stimulus()
        print_mem_usage()
        self.enable_modifications()

        if not self.config.cli_options.disable_reports:
            self.enable_reports()
        print_mem_usage()

        self.sim_init()
        assert self._sim_ready, "sim_init should have set this"

    def _coreneuron_restore(self):
        """Restore CoreNEURON simulation state.

        This method sets up the CoreNEURON environment for restoring a simulation:
        - load targets
        - enable replay
        - enable reports (this writes also report.conf)
        - write sim.conf
        - set and link coreneuron_datadir to the old restore one
        """
        log_stage(" =============== CORENEURON RESTORE ===============")
        self.load_targets()
        self.enable_replay()
        if not self.config.cli_options.disable_reports:
            self.enable_reports()

        self._core.write_sim_config()
        self._core.link_restore_data()

        self._sim_ready = True

    def _build_model(self):
        """Build the model

        Internally it calls _build_single_model, over multiple
        cycles if necessary.

        Note: only relevant for coreNeuron
        """
        self._n_cycles = self._balance.compute_n_cycles(self._target_spec)

        # Without multi-cycle, it's a trivial model build.
        # sub_targets is False
        if self._n_cycles == 1:
            self._build_single_model()
            return

        logging.info("MULTI-CYCLE RUN: %s Cycles", self._n_cycles)
        target = self._target_manager.get_target(self._target_spec)
        TimerManager.archive(archive_name="Before Cycle Loop")

        PopulationNodes.freeze_offsets()

        if self.config.execution.loadbal_mode != LoadBalanceMode.Memory:
            sub_targets = target.generate_subtargets(self._n_cycles)

        for cycle_i in range(self._n_cycles):
            logging.info("")
            logging.info("-" * 60)
            log_stage(f"==> CYCLE {cycle_i + 1} (OUT OF {self._n_cycles})")
            logging.info("-" * 60)

            self.clear_model()

            if self.config.execution.loadbal_mode != LoadBalanceMode.Memory:
                nodesets = {}
                for cur_target in sub_targets[cycle_i]:
                    self._target_manager.register_target(cur_target)
                    pop = next(iter(cur_target.population_names))
                    nodesets[pop] = cur_target.name
                self.runtime.set_cycle_targets(nodesets)

            self._cycle_i = cycle_i
            self._build_single_model()

            # Move generated files aside (to be merged later)
            if MPI.rank == 0:
                base_filesdat = ospath.join(self.core_config.datadir, "files")
                os.rename(base_filesdat + ".dat", base_filesdat + f"_{cycle_i}.dat")
            # Archive timers for this cycle
            TimerManager.archive(archive_name=f"Cycle Run {cycle_i + 1:d}")

        if MPI.rank == 0:
            self._core.merge_filesdat(self._n_cycles)

    # -
    def _instantiate_simulation(self):
        """Initialize the simulation

        - load targets
        - check connections
        - build the model
        """
        # Keep the initial RSS for the SHM file transfer calculations
        self._core.initial_rss = SHMUtil.get_node_rss()
        print_mem_usage()

        self.load_targets()

        # Check connection block configuration and raise warnings for overriding
        # parameters
        self.config.check_connections_configure(self._target_manager)

        self._build_model()

    # -
    @timeit(name="finished Run")
    def run(self, cleanup=True):
        """Prepares and launches the simulation according to the loaded config.
        If '--only-build-model' option is set, simulation is skipped.

        Args:
            cleanup (bool): Free up the model and intermediate files [default: true]
                Rationale is: the high-level run() method it's typically for a
                one shot simulation so we should cleanup. If not it can be set to False
        """
        if self.config.cli_options.dry_run:
            log_stage("============= DRY RUN (SKIP SIMULATION) =============")
            if not self._dry_run_stats.cell_memory_usage.preloaded:
                self._dry_run_stats.collect_all_mpi()
                self._dry_run_stats.export_cell_memory_usage()
            self._dry_run_stats.estimate_cell_memory()
            self._dry_run_stats.display_total()
            self._dry_run_stats.display_node_suggestions()
            ranks = self._dry_run_stats.get_num_target_ranks(
                self.config.cli_options.num_target_ranks
            )
            try:
                self._dry_run_stats.distribute_cells_with_validation(
                    ranks, self.config.execution.modelbuilding_steps
                )
            except RuntimeError:
                logging.exception("Dry run failed")
            return

        if not self.config.cli_options.simulate_model:
            self.sim_init()
            log_stage("======== [SKIPPED] SIMULATION (MODEL BUILD ONLY) ========")
        elif not self.config.execution.build_model:
            log_stage("============= SIMULATION (SKIP MODEL BUILD) =============")
            # coreneuron needs the report file created
            self._run_coreneuron()
        else:
            log_stage("======================= SIMULATION =======================")
            self.run_all()

        # Create SUCCESS file if the simulation finishes successfully
        if self._success_file:
            self._touch_file(self._success_file)
            logging.info("Finished! Creating .SUCCESS file: '%s'", self._success_file)
        else:
            logging.info(
                "Finished! Skipping .SUCCESS file creation:"
                " config was passed as a libsonata.SimulationConfig object (no file path)"
            )

        # Save seclamp holding currents for gap junction user corrections
        if (
            gj_target_pop := self.config.settings.beta_features.get("gapjunction_target_population")
        ) and self.config.settings.beta_features.get("procedure_type") == "find_holding_current":
            gj_manager = self._circuits.get_edge_manager(
                gj_target_pop, gj_target_pop, GapJunctionManager
            )
            gj_manager.save_seclamp()

        self._runner.move_dumpcellstates_to_output_root()

        if cleanup:
            self.cleanup()

    @staticmethod
    @run_only_rank0
    def _remove_file(file_name):
        import contextlib

        with contextlib.suppress(FileNotFoundError):
            os.remove(file_name)

    @staticmethod
    @run_only_rank0
    def _touch_file(file_name):
        with open(file_name, "a", encoding="utf-8"):
            os.utime(file_name, None)
