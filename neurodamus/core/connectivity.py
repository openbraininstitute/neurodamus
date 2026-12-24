"""Plan connectivity without opening files or constructing managers."""

import logging
from dataclasses import dataclass

from neurodamus.io.population_config import EdgePopulationConfig, NodePopulationConfig


@dataclass(frozen=True)
class EdgeLoad:
    edge: EdgePopulationConfig
    manager: type
    circuit: NodePopulationConfig | None = None


@dataclass(frozen=True)
class ConnectivityPlan:
    """Two ordered batches separated by an MPI checkpoint at execution time."""

    inner: tuple[EdgeLoad, ...]
    projections: tuple[EdgeLoad, ...]

    @classmethod
    def build(cls, circuits, projections, options, managers, *, inner_manager=None):
        # Circuits have already been sorted by engine precedence, then population name.
        # Load balancing may request just one circuit and a specific manager.
        inner = []
        for circuit in circuits:
            if circuit.inner_edge is None:
                logging.info("%s: No connectivity set as internal. See projections", circuit.name)
                continue
            if options.restrict_connectivity >= 2:
                continue
            manager = inner_manager or circuit.engine.InnerConnectivityCls
            if manager is not None:
                inner.append(EdgeLoad(circuit.inner_edge, manager, circuit))

        external = []
        if options.restrict_connectivity < 1:
            for edge in projections:
                manager = managers.get(edge.connection_type)
                if not manager:
                    raise RuntimeError(
                        f"No Engine to handle connectivity of type '{edge.connection_type}'"
                    )
                external.append(EdgeLoad(edge, manager))
        return cls(tuple(inner), tuple(external))
