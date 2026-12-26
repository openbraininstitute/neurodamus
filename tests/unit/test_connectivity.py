"""Tests for which edge populations are loaded, and in what order."""

import pytest

from neurodamus.core.connectivity import edges_to_load
from neurodamus.io.population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    PopulationLocation,
)


def _edge(name, source, target, connection_type=ConnectionTypes.Synaptic):
    return EdgePopulationConfig(
        location=PopulationLocation("edges.h5", name),
        source=source,
        destination=target,
        connection_type=connection_type,
        file_source=source,
        file_target=target,
    )


EDGES = [
    _edge("glia", "A", "astro", ConnectionTypes.NeuroGlial),
    _edge("A-B", "A", "B"),
    _edge("B-B", "B", "B", ConnectionTypes.PointProcess),
    _edge("gap", "A", "A", ConnectionTypes.GapJunction),
    _edge("A-A 2", "A", "A"),
    _edge("exp2syn", "A", "A", ConnectionTypes.Exp2Syn),
    _edge("A-A 1", "A", "A"),
]
RECURRENT = ["A-A 2", "A-A 1", "B-B"]
OTHERS = ["glia", "A-B", "gap", "exp2syn"]


@pytest.mark.parametrize(
    ("restrict_connectivity", "expected"),
    [(False, RECURRENT + OTHERS), (0, RECURRENT + OTHERS), (1, RECURRENT), (2, [])],
)
def test_edges_to_load(restrict_connectivity, expected):
    edges = edges_to_load(EDGES, ["A", "B", "astro"], restrict_connectivity)
    assert [edge.location.population for edge in edges] == expected


def test_recurrent_synapses_follow_the_order_of_the_node_populations():
    edges = edges_to_load(EDGES, ["astro", "B", "A"], restrict_connectivity=1)
    assert [edge.location.population for edge in edges] == ["B-B", "A-A 2", "A-A 1"]


def test_skipped_edges_are_reported(caplog):
    edges_to_load(EDGES, ["A", "B", "astro"], restrict_connectivity=1)
    skipped = [r.args[0] for r in caplog.records if "restrict_connectivity" in r.message]
    assert skipped == OTHERS
