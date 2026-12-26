"""Decide which edge populations are loaded, and in what order."""

import logging
from collections.abc import Iterable

from neurodamus.io.population_config import EdgePopulationConfig


def edges_to_load(
    edges: Iterable[EdgePopulationConfig],
    node_populations: Iterable[str],
    restrict_connectivity: int = 0,
) -> list[EdgePopulationConfig]:
    """Select the edge populations to load, and sort them by loading order.

    The recurrent synapses come first, in the order of the node populations. Other edges can depend
    on them: neuro-glial connections attach to the synapses of the neurons. Otherwise the order of
    the edges is kept, as it can influence the results.

    Args:
        edges: The edge populations, in the order of the configuration.
        node_populations: The names of the node populations, sorted by engine precedence.
        restrict_connectivity: The CLI option: 0 to load all the edges, 1 to only load the
            recurrent synapses, 2 to load none.
    """
    rank = {name: i for i, name in enumerate(node_populations)}
    recurrent: list[EdgePopulationConfig] = []
    others: list[EdgePopulationConfig] = []
    for edge in edges:
        is_recurrent = edge.is_recurrent_synaptic
        if restrict_connectivity >= (2 if is_recurrent else 1):
            logging.warning(
                "Skipped edge population %s (restrict_connectivity)", edge.location.population
            )
            continue
        (recurrent if is_recurrent else others).append(edge)
    recurrent.sort(key=lambda edge: rank.get(edge.source, len(rank)))
    return recurrent + others
