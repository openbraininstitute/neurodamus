"""Execution order and manager reuse within a connectivity plan."""

from types import SimpleNamespace
from unittest.mock import Mock, call
from weakref import ref

import pytest

from neurodamus.connectivity_builder import ConnectivityBuilder
from neurodamus.core.configuration import CliOptions
from neurodamus.core.connectivity import ConnectivityPlan, EdgeLoad
from neurodamus.io.population_config import NodePopulationConfig, PopulationLocation
from neurodamus.node import Node


@pytest.mark.parametrize("dry_run", [False, True])
def test_shared_manager_and_collectives(monkeypatch, dry_run):
    manager = Mock(is_file_open=True)
    mpi = Mock(size=2, check_no_errors=manager.checkpoint)
    monkeypatch.setattr("neurodamus.connectivity_builder.MPI", mpi)
    monkeypatch.setattr("neurodamus.core._utils.MPI", mpi)
    circuits = Mock(alias={})
    circuits.unalias_pop_keys.side_effect = lambda src, dst: (src, dst)
    circuits.get_create_edge_manager.return_value = manager
    circuits.get_edge_managers.return_value = [manager]
    targets = Mock()
    targets.get_target.side_effect = lambda spec: SimpleNamespace(
        population_names=[] if spec.population in {"virtual", "empty"} else ["A"]
    )
    rule = SimpleNamespace(source="A:src", destination="A:dst")
    config = SimpleNamespace(cli_options=CliOptions(dry_run=dry_run))
    runtime = SimpleNamespace(config=config, connections=[rule])

    def step(name, source, circuit=None, destination="A"):
        edge = SimpleNamespace(
            location=PopulationLocation("edges.h5", name), source=source, destination=destination
        )
        return EdgeLoad(edge, Mock, circuit)

    inner = step("inner", "A", NodePopulationConfig())
    projections = (step("first", "A"), step("second", "A"), step("external", "virtual"))
    empty = step("empty", "A", destination="empty")
    plan = ConnectivityPlan((inner,), (*projections, empty))
    ConnectivityBuilder(circuits, targets, runtime).build(plan)

    create = call.create_connections(get_conn_stats=dry_run)
    expected = [create, call.checkpoint()]  # already-open inner manager
    for projection in projections:
        edge = projection.edge
        expected.append(call.open_edge_location(edge.location, src_pop_name=edge.source))
        expected.extend([create, call.checkpoint()])
    expected.append(call.checkpoint())  # empty projection still synchronizes
    if not dry_run:
        expected.append(call.configure_connections(rule))
    assert manager.method_calls == expected


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig"}],
    indirect=True,
)
def test_rebuild_uses_current_managers(create_tmp_simulation_config_file):
    node = Node(create_tmp_simulation_config_file)
    node.load_targets()
    node.create_cells()
    node.create_synapses()
    previous = ref(node.circuits.get_edge_manager("RingA", "RingA"))

    node.clear_model()
    node.create_cells()
    node.create_synapses()
    current = node.circuits.get_edge_manager("RingA", "RingA")
    assert current is not None
    assert current is not previous()
