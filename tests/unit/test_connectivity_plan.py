"""Runtime planning must preserve engine precedence and SONATA edge order."""

from types import SimpleNamespace

import pytest

from neurodamus.core.configuration import CliOptions
from neurodamus.core.connectivity import ConnectivityPlan
from neurodamus.io.population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
)


def edge(name, population):
    return EdgePopulationConfig(
        location=PopulationLocation("edges.h5", name),
        source=population,
        destination=population,
        connection_type=ConnectionTypes.Synaptic,
        file_source=population,
        file_target=population,
    )


@pytest.mark.parametrize(
    ("restriction", "inner_names", "external_names"),
    [(0, ["Z", "A"], ["later", "last"]), (1, ["Z", "A"], []), (2, [], [])],
)
def test_plan_order_and_restrictions(restriction, inner_names, external_names):
    circuits = [
        NodePopulationConfig(
            location=PopulationLocation("nodes.h5", name),
            inner_edge=edge(name, name),
            engine=SimpleNamespace(InnerConnectivityCls=manager),
        )
        for name, manager in [("Z", int), ("A", str)]
    ]
    plan = ConnectivityPlan.build(
        circuits,
        [edge("later", "A"), edge("last", "Z")],
        CliOptions(restrict_connectivity=restriction),
        {ConnectionTypes.Synaptic: float} if not restriction else {},
    )
    assert [step.edge.location.population for step in plan.inner] == inner_names
    assert [step.edge.location.population for step in plan.projections] == external_names
    assert [step.manager for step in plan.inner] == [int, str][: len(inner_names)]
    assert all(step.manager is float for step in plan.projections)


def test_load_balance_uses_explicit_manager_without_engine_lookup():
    circuit = NodePopulationConfig(inner_edge=edge("local", "A"))
    plan = ConnectivityPlan.build([circuit], [], CliOptions(), {}, inner_manager=int)
    assert len(plan.inner) == 1
    assert plan.inner[0].manager is int
    assert plan.inner[0].circuit is circuit
    assert not plan.projections
