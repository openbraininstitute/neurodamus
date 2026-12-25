# Neurodamus
# Copyright 2018 - Blue Brain Project, EPFL
from __future__ import annotations

import logging
from os import path as ospath

from .cell_distributor import LoadBalance, LoadBalanceMode
from .core import MPI
from .core.nodeset import PopulationNodes
from .target_manager import TargetSpec
from .utils.logging import log_stage
from .utils.memory import DryRunStats


class LoadBalancePlanner:
    """Sample the current circuit when no cached distribution is available."""

    def __init__(self, cells, connectivity):
        self.cells = cells
        self.connectivity = connectivity
        self.runtime = cells.runtime
        self.config = self.runtime.config
        self.target_manager = cells.target_manager
        self.stats = None
        self.needs_reset = False

    def compute(self, cycle):
        """In case the user requested load-balance this function instantiates a
        CellDistributor to split cells and balance those pieces across the available CPUs.
        """
        log_stage("Computing Load Balance")
        circuit = None
        for name, circuit in self.runtime.circuits.items():
            if circuit.population_type != "virtual":
                logging.info("Activating experimental LB for Sonata circuit '%s'", name)
                break
        if circuit is None:
            logging.warning(
                "Cannot calculate the load balance because no non-virtual circuit is found"
            )
            return None

        if not circuit.nodes_file:
            logging.info(" => No circuit for Load Balancing. Skipping... ")
            return None

        _ = PopulationNodes.offset_freezer()  # Dont offset while in loadbal

        # Info about the cells to be distributed
        target_spec = TargetSpec(circuit.target.nodeset_name, circuit.target.population_name)
        target = self.target_manager.get_target(target_spec)

        # Check / set load balance mode
        lb_mode = LoadBalance.select_lb_mode(self.config, target)
        if lb_mode == LoadBalanceMode.RoundRobin:
            return None
        if lb_mode == LoadBalanceMode.Memory:
            logging.info("Load Balancing ENABLED. Mode: Memory")
            return self._memory_mode_load_balancing(cycle)

        # Build load balancer as per requested options
        node_path = circuit.nodes_file
        pop = target_spec.population
        load_balancer = LoadBalance(lb_mode, node_path, pop, self.target_manager)

        if load_balancer.valid_load_distribution(target_spec):
            logging.info("Load Balancing done.")
            return load_balancer

        logging.info("Could not reuse load balance data. Doing a Full Load-Balance")
        cell_dist = self.cells.new_node_manager(circuit)
        with load_balancer.generate_load_balance(target_spec, cell_dist):
            # Instantiate the circuit cells and synapses to evaluate complexities
            cell_dist.finalize()
            self.cells.finalize_populations()
            self.connectivity.load_balance_edges(circuit)

        # reset since we instantiated with RR distribution
        self.needs_reset = True

        return load_balancer

    def _memory_mode_load_balancing(self, cycle):
        filename = f"allocation_r{MPI.size}_c{self.config.execution.modelbuilding_steps}.pkl.gz"

        file_exists = ospath.exists(filename)
        MPI.barrier()

        self.stats = DryRunStats()
        if file_exists:
            alloc = self.stats.import_allocation_stats(filename, cycle)
        else:
            logging.warning("Allocation file not found. Generating on-the-fly.")

            self.stats.try_import_cell_memory_usage()
            if not self.stats.cell_memory_usage.preloaded:
                logging.warning("Cell memory usage file not found. Computing on-the-fly.")
                for circuit in self.runtime.circuits.values():
                    if circuit.population_type == "biophysical":
                        cell_distributor = self.cells.new_node_manager(
                            circuit,
                            loader_opts={
                                "load_mode": "load_nodes_metype",
                                "dry_run_stats": self.stats,
                            },
                        )
                        cell_distributor.finalize(dry_run_stats_obj=self.stats)

                        # Compute synapse memory usage per metype
                        self.cells.finalize_populations()
                        self.connectivity.load_balance_edges(
                            circuit, dry_run_stats=self.stats, get_conn_stats=True
                        )

                plan = self.config.connectivity_plan(circuits=())
                for step in plan.projections:
                    self.connectivity.load_projection(
                        step, dry_run_stats=self.stats, get_conn_stats=True
                    )

                self.stats.collect_all_mpi()
                self.stats.export_cell_memory_usage()

            alloc, _, _ = self.stats.distribute_cells_with_validation(
                MPI.size, self.config.execution.modelbuilding_steps
            )

            # reset since we instantiated
            self.needs_reset = True

        for pop, ranks in alloc.items():
            for rank, gids in ranks.items():
                logging.debug("Population: %s, Rank: %s, Number of GIDs: %s", pop, rank, len(gids))
        return alloc

    def compute_n_cycles(self, target_spec):
        """Determine the number of model-building cycles

        It is based on configuration and system constraints.
        """
        n_cycles = self.config.execution.modelbuilding_steps
        # No multi-cycle. Trivial result, this is always possible
        if n_cycles == 1:
            return n_cycles

        target = self.target_manager.get_target(target_spec)
        target_name = target_spec.name
        max_cell_count = target.max_gid_count_per_population()
        logging.info(
            "Simulation target: %s, Max cell count per population: %d", target_name, max_cell_count
        )

        if (
            self.config.use_coreneuron
            and max_cell_count / n_cycles < MPI.size
            and max_cell_count > 0
        ):
            # coreneuron with no. ranks >> no. cells
            # need to assign fake gids to artificial cells in empty threads
            # during module building fake gids start from max_gid + 1
            # currently not support engine plugin where target is loaded later
            # We can always have only 1 cycle. coreneuron throws an error if a
            # rank does not have cells during a cycle. There is a way to prevent
            # this for unbalanced multi-populations but if more than one cycle
            # happens on a rank without instantiating cells another error raises.
            # Thus, the number of cycles should be rounded down; on the safe side
            max_num_cycles = int(max_cell_count / MPI.size) or 1
            if n_cycles > max_num_cycles:
                logging.warning(
                    "Your simulation is using multi-cycle without enough cells.\n"
                    "  => Number of cycles has been automatically set to the max: %d",
                    max_num_cycles,
                )
                n_cycles = max_num_cycles
        return n_cycles
