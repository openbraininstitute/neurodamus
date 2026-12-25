# Neurodamus
# Copyright 2018 - Blue Brain Project, EPFL
from __future__ import annotations

import itertools
import logging
import shutil
from collections import defaultdict

import libsonata

from .allen_point import Exp2SynSynapseRuleManager
from .cell_distributor import CellDistributor, GlobalCellManager, VirtualCellPopulation
from .connection_manager import SynapseRuleManager
from .core import mpi_no_errors, run_only_rank0
from .core._engine import EngineBase
from .core.configuration import ConfigurationError
from .core.nodeset import PopulationNodes
from .gap_junction import GapJunctionManager
from .io.population_config import ConnectionTypes, NodePopulationConfig
from .neuromodulation_manager import NeuroModulationManager
from .ngv import GlioVascularManager
from .target_manager import TargetManager
from .utils.logging import log_stage, log_verbose
from .utils.memory import print_mem_usage
from .utils.timeit import timeit


class METypeEngine(EngineBase):
    CellManagerCls = CellDistributor
    InnerConnectivityCls = SynapseRuleManager
    ConnectionTypes = {
        None: SynapseRuleManager,
        ConnectionTypes.Synaptic: SynapseRuleManager,
        ConnectionTypes.GapJunction: GapJunctionManager,
        ConnectionTypes.NeuroModulation: NeuroModulationManager,
        ConnectionTypes.Exp2Syn: Exp2SynSynapseRuleManager,
    }
    CircuitPrecedence = 0


class CircuitManager:
    """Holds and manages populations and associated nodes and edges

    All nodes must have a name or read from sonata pop name
    As so, Sonata is preferred when using multiple node files
    """

    def __init__(self, runtime):
        self.config = runtime.config
        self.node_managers = {}  # dict {pop_name -> cell_manager}  # nrn pop is None
        self.virtual_node_managers = {}  # same, but for virtual ones (no cells)
        # dict {(src_pop, dst_pop) -> list[synapse_manager]}
        self.edge_managers = defaultdict(list)
        self.alias = {}  # dict {name -> pop_name}
        self.global_manager = GlobalCellManager(runtime)
        self.global_target = TargetManager.create_global_target()

    def initialized(self):
        return bool(self.node_managers)

    def register_node_manager(self, cell_manager):
        pop = cell_manager.population_name
        if pop in self.node_managers:
            raise ConfigurationError(f"Already existing node manager for population {pop}")
        self.node_managers[pop] = cell_manager
        self.alias[cell_manager.circuit_name] = pop
        self.global_manager.register_manager(cell_manager)
        if cell_manager.is_initialized():
            self.global_target.append_nodeset(cell_manager.local_nodes)

    def get_node_manager(self, name):
        name = self.alias.get(name, name)
        return self.node_managers.get(name)

    def has_population(self, pop_name):
        return pop_name in self.node_managers

    def unalias_pop_keys(self, source, destination):
        """Un-alias population names"""
        return self.alias.get(source, source), self.alias.get(destination, destination)

    def get_edge_managers(self, source, destination):
        edge_pop_keys = self.unalias_pop_keys(source, destination)
        return self.edge_managers.get(edge_pop_keys) or []

    def get_edge_manager(self, source, destination, conn_type=SynapseRuleManager):
        managers = [
            manager
            for manager in self.get_edge_managers(source, destination)
            if isinstance(manager, conn_type)
        ]
        return managers[0] if managers else None

    def get_create_edge_manager(
        self, conn_type, source, destination, src_target, manager_args=(), **kw
    ):
        source, destination = self.unalias_pop_keys(source, destination)
        manager = self.get_edge_manager(source, destination, conn_type)
        if manager:
            if isinstance(manager, GlioVascularManager):
                manager.validate_configuration(manager_args[0])
            return manager

        if not self.has_population(destination):
            raise ConfigurationError("Can't find projection Node population: " + destination)

        src_manager = self.node_managers.get(source) or self.virtual_node_managers.get(source)
        if src_manager is None:  # src manager may not exist -> virtual
            log_verbose("No known population %s. Creating Virtual src for projection", source)
            if conn_type not in {SynapseRuleManager, GlioVascularManager}:
                raise ConfigurationError("Custom connections require instantiated source nodes")
            src_manager = VirtualCellPopulation(source, None, src_target.name)

        target_cell_manager = kw["cell_manager"] = self.node_managers[destination]
        kw["src_cell_manager"] = src_manager
        manager = conn_type(*manager_args, **kw)
        self.edge_managers[source, destination].append(manager)
        target_cell_manager.register_connection_manager(manager)
        return manager

    def all_node_managers(self):
        return self.node_managers.values()

    def all_synapse_managers(self):
        return itertools.chain.from_iterable(self.edge_managers.values())

    @run_only_rank0
    def write_population_offsets(self, pop_offsets, alias_pop, virtual_pop_offsets):
        """Write population_offsets where appropriate

        It is needed for retrieving population offsets for reporting and replay at restore time.

        Format population name::gid offset::population alias
        The virtual population offset is also written for synapse replay in restore.
        The data comes from outside because pop_offsets are not initialized
        in a restore scenario.
        """
        # populations_offset is necessary in output_path
        output_path = self.config.populations_offset_output_path(create=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(
                "{}::{}::{}\n".format(pop or " ", pop_offsets[pop], alias or " ")
                for alias, pop in alias_pop.items()
            )
            f.writelines(
                "{}::{}::{}\n".format(pop, offset, "virtual")
                for pop, offset in virtual_pop_offsets.items()
            )

        # Add a file in save_path too if required
        if self.config.execution.save:
            save_path = self.config.populations_offset_save_path(create=True)
            shutil.copy(output_path, save_path)

    def get_population_offsets(self):
        pop_offsets = {
            pop_name: node_manager.local_nodes.offset
            for pop_name, node_manager in self.node_managers.items()
        }
        alias_pop = dict(self.alias)
        return pop_offsets, alias_pop

    def get_virtual_population_offsets(self):
        pop_offsets = {
            pop_name: node_manager.local_nodes.offset
            for pop_name, node_manager in self.virtual_node_managers.items()
        }
        return pop_offsets

    def read_population_offsets(self, file_path=None):
        """Read population offsets from populations_offset.dat"""
        pop_offsets = {}
        alias_pop = {}
        virtual_pop_offsets = {}
        with open(
            file_path or self.config.populations_offset_restore_path(), encoding="utf-8"
        ) as f:
            for line in f:
                pop, offset, alias = line.strip().split("::")
                pop = pop or None
                alias = alias or None
                if alias == "virtual":
                    virtual_pop_offsets[pop] = int(offset)
                else:
                    pop_offsets[pop] = int(offset)
                    alias_pop[alias] = pop

        return pop_offsets, alias_pop, virtual_pop_offsets

    def write_and_get_population_offsets(self) -> tuple[dict, dict, dict]:
        """Retrieve population offsets from the circuit or restore them,
        write the offsets, and return them.

        Returns:
            tuple[dict, dict, dict]:
                - pop_offsets: Mapping of population names to GID offsets.
                - alias_pop: Mapping of population aliases to population names.
                - virtual_pop_offsets: Mapping of virtual population names to offsets.
        """
        if self.initialized():
            pop_offsets, alias_pop = self.get_population_offsets()
            virtual_pop_offsets = self.get_virtual_population_offsets()
        else:
            # restore way
            pop_offsets, alias_pop, virtual_pop_offsets = self.read_population_offsets()
        self.write_population_offsets(
            pop_offsets, alias_pop, virtual_pop_offsets=virtual_pop_offsets
        )
        return pop_offsets, alias_pop, virtual_pop_offsets

    def __del__(self):
        """De-init. Edge managers must be destructed first"""
        del self.edge_managers
        del self.virtual_node_managers
        del self.node_managers


class CircuitBuilder:
    """Build and register populations for one model cycle."""

    def __init__(self, runtime, circuits, target_manager):
        self.runtime = runtime
        self.circuits = circuits
        self.target_manager = target_manager

    def _new_virtual_node_manager(self, circuit):
        """Instantiate a new virtual node manager explicitly."""
        pop = libsonata.NodeStorage(circuit.nodes_file).open_population(circuit.name)
        virtual_cell_manager = VirtualCellPopulation(circuit.name, list(range(pop.size)))
        self.circuits.virtual_node_managers[circuit.name] = virtual_cell_manager
        self.circuits.global_target.append_nodeset(virtual_cell_manager.local_nodes)
        return virtual_cell_manager

    def new_node_manager(self, circuit: NodePopulationConfig, *, load_balancer=None, **kwargs):
        if circuit.population_type == "virtual":
            return self._new_virtual_node_manager(circuit)
        engine = circuit.engine or METypeEngine
        manager_cls = engine.CellManagerCls or CellDistributor
        cell_manager = manager_cls(circuit, self.target_manager, **kwargs)
        cell_manager.load_nodes(load_balancer, **kwargs)
        self.circuits.register_node_manager(cell_manager)
        return cell_manager

    @mpi_no_errors
    @timeit(name="Cell creation")
    def create_cells(self, load_balance, cycle, stats):
        """Instantiate and distributes the cells of the network.
        Any targets will be updated to know which cells are local to the cpu.
        """
        if self.runtime.config.cli_options.dry_run:
            logging.info("Memory usage after inizialization:")
            print_mem_usage()
            loader_opts = {"dry_run_stats": stats}
        else:
            loader_opts = {}

        loader_opts["cycle_i"] = cycle

        # Check dynamic attributes required before loading cells
        self.runtime.cell_requirements = self.runtime.config.cell_requirements(self.target_manager)

        log_stage("LOADING NODES")
        config = self.runtime.config.cli_options
        if not load_balance:
            logging.info("Load-balance object not present. Continuing Round-Robin...")

        for name, circuit in self.runtime.circuits.items():
            log_stage("Circuit %s", name)
            if config.restrict_node_populations and name not in config.restrict_node_populations:
                logging.warning("Skipped node population (restrict_node_populations)")
                continue
            self.new_node_manager(
                circuit,
                load_balancer=load_balance,
                loader_opts=loader_opts,
            )

        PopulationNodes.freeze_offsets()  # Dont offset further, could change gids

        # Let the cell managers have any final say in the cell objects
        log_stage("FINALIZING CIRCUIT CELLS")

        for cell_manager in self.circuits.all_node_managers():
            log_stage("Circuit %s", cell_manager.circuit_name or "(default)")
            if self.runtime.config.cli_options.dry_run:
                cell_manager.finalize(dry_run_stats_obj=stats)
            else:
                cell_manager.finalize()

        self.finalize_populations()

    def finalize_populations(self):
        """Resolve rules only after the active populations and aliases are known."""
        self.circuits.global_manager.finalize()
        self.runtime.resolve_connections(self.circuits.alias)
