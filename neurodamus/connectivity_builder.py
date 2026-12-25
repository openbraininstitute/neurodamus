"""Execute connectivity plans against the current model's managers."""

import logging

from .connection_manager import SynapseRuleManager
from .core import MPI, mpi_no_errors
from .core.configuration import ConfigurationError
from .core.connectivity import ConnectivityPlan, EdgeLoad
from .target_manager import TargetSpec
from .utils.logging import log_stage


class ConnectivityBuilder:
    def __init__(self, circuits, target_manager, runtime):
        self.circuits = circuits
        self.target_manager = target_manager
        self.runtime = runtime

    def build(self, plan: ConnectivityPlan, **options):
        for step in plan.inner:
            self._load_edge(step, **options)

        # NGV projections depend on the inner managers being ready on all ranks.
        MPI.check_no_errors()
        log_stage("Handling projections...")
        for step in plan.projections:
            self.load_projection(step, **options)

        if not self.runtime.config.cli_options.dry_run:
            log_stage("Configuring connections...")
            for rule in self.runtime.connections:
                self._configure(rule)
            logging.info("Done, but waiting for all ranks")

    def load_balance_edges(self, circuit, **options):
        plan = self.runtime.config.connectivity_plan(
            (circuit,), (), inner_manager=SynapseRuleManager
        )
        for step in plan.inner:
            self._load_edge(step, **options)

    @mpi_no_errors
    def load_projection(self, step, **options):
        # One collective per projection, not per locally resolved population pair.
        self._load_edge(step, **options)

    def _edge_targets(self, step: EdgeLoad):
        """Resolve current-cycle targets only after node aliases have been registered."""
        edge, circuit = step.edge, step.circuit
        src, dst = self.circuits.unalias_pop_keys(edge.source, edge.destination)
        if circuit is not None:
            if edge.source and edge.destination and edge.source != edge.destination:
                raise ConfigurationError("Inner connectivity with different populations")
            if dst not in self.runtime.config.cli_options.restrict_node_populations:
                logging.warning("Skipped connectivity (restrict_node_populations)")
                return
            target = TargetSpec(circuit.target.nodeset_name, circuit.target.population_name)
            if target.population is None:
                target.population = self.circuits.alias.get(circuit.name)
            yield src, dst, target
            return

        source = TargetSpec(None, src)
        src_target = self.target_manager.get_target(source)
        dst_target = self.target_manager.get_target(TargetSpec(None, dst))
        # An unknown source can be a virtual population.
        for src_pop in src_target.population_names or [source.population]:
            for dst_pop in dst_target.population_names:
                yield src_pop, dst_pop, source

    def _load_edge(self, step: EdgeLoad, **options):
        edge = step.edge
        get_stats = options.get("get_conn_stats", self.runtime.config.cli_options.dry_run)
        logging.info(
            "Processing edge file %s, pop: %s", edge.location.file, edge.location.population
        )
        for src, dst, target in self._edge_targets(step):
            manager = self.circuits.get_create_edge_manager(
                step.manager,
                src,
                dst,
                target,
                (step.circuit or edge, self.target_manager),
                **options,
            )
            # Inner managers may already be open. Each projection selects its own population.
            if step.circuit is None:
                manager.open_edge_location(edge.location, src_pop_name=src)
            elif not manager.is_file_open:
                manager.open_edge_location(edge.location)
            if step.circuit is None or manager.is_file_open:
                manager.create_connections(get_conn_stats=get_stats)

    def _configure(self, rule):
        source = TargetSpec(rule.source, None)
        destination = TargetSpec(rule.destination, None)
        source.population, destination.population = self.circuits.unalias_pop_keys(
            source.population, destination.population
        )
        src_target = self.target_manager.get_target(source)
        dst_target = self.target_manager.get_target(destination)
        for src in src_target.population_names:
            for dst in dst_target.population_names:
                for manager in self.circuits.get_edge_managers(src, dst):
                    logging.debug("Using connection manager: %s", manager)
                    manager.configure_connections(rule)
