"""Tests for the typed population settings and how they are loaded from a SONATA circuit."""

import json
from types import SimpleNamespace

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.core.configuration import load_simulation_config
from neurodamus.io.population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)


@pytest.mark.parametrize(
    "create_tmp_simulation_config",
    [{"simconfig_fixture": "ringtest_baseconfig"}],
    indirect=True,
)
def test_ringtest_population(create_tmp_simulation_config):
    loaded = load_simulation_config(create_tmp_simulation_config)
    assert loaded.circuits["RingA"] == NodePopulationConfig(
        location=PopulationLocation(str(RINGTEST_DIR / "nodes_A.h5"), "RingA"),
        target=PopulationTarget("Mosaic", "RingA"),
        population_type="biophysical",
        morphologies_dir=str(RINGTEST_DIR / "morphologies/asc"),
        morphology_format="asc",
        models_dir=str(RINGTEST_DIR / "hoc"),
    )
    assert loaded.edges[0] == EdgePopulationConfig(
        location=PopulationLocation(
            str(RINGTEST_DIR / "local_edges_A.h5"), "RingA__RingA__chemical"
        ),
        source="RingA",
        destination="RingA",
        connection_type=ConnectionTypes.Synaptic,
        file_source="RingA",
        file_target="RingA",
    )


def test_empty_population():
    config = NodePopulationConfig.empty()
    assert config.nodes_file is None
    assert config.name is None
    assert config.morphologies_dir is None


def test_changing_the_target_keeps_the_population_identity():
    config = NodePopulationConfig(
        location=PopulationLocation("nodes.h5", "A"), target=PopulationTarget("All", "A")
    )
    config.target.nodeset_name = "cycle1"
    assert config.name == "A"
    assert config.nodes_file == "nodes.h5"
    assert NodePopulationConfig.empty().target is not NodePopulationConfig.empty().target


def _edge(name, source="A", target="A", type_="chemical"):
    return name, SimpleNamespace(source=source, target=target, type=type_)


@pytest.fixture
def load_edges(monkeypatch):
    """Load the given edge populations between a node population A and the astrocytes."""

    def load(*edges, vasculature=True):
        edges = dict(edges)
        nodes = {"A": "biophysical", "astro": "astrocyte"}
        if vasculature:
            nodes["vessels"] = "vasculature"
        networks = {"edges": [{"populations": list(edges)}]}
        circuit = SimpleNamespace(
            node_sets_path="",
            node_populations=set(nodes),
            expanded_json=json.dumps({"networks": networks}),
            edge_population=edges.get,
            edge_population_properties=lambda name: SimpleNamespace(
                type=edges[name].type, elements_path="/edges.h5"
            ),
            node_population_properties=lambda name: SimpleNamespace(
                type=nodes[name],
                elements_path=f"/{name}.h5",
                morphologies_dir="",
                biophysical_neuron_models_dir="",
                alternate_morphology_formats={},
            ),
        )
        monkeypatch.setattr(libsonata.CircuitConfig, "from_file", lambda _path: circuit)
        contents = {
            "network": "/circuit_config.json",
            "node_set": "All",
            "run": {"random_seed": 1, "dt": 0.1, "tstop": 1},
        }
        return load_simulation_config(libsonata.SimulationConfig(json.dumps(contents), "/"))

    return load


def test_edges_keep_the_order_of_the_circuit(load_edges):
    config = load_edges(_edge("gap", type_="electrical"), _edge("second"), _edge("first"))
    assert [edge.location.population for edge in config.edges] == ["gap", "second", "first"]


def test_neuroglial_edges_are_reversed(load_edges):
    config = load_edges(_edge("glia", "astro", "A", "synapse_astrocyte"))
    (edge,) = config.edges
    assert (edge.source, edge.destination) == ("A", "astro")
    assert (edge.file_source, edge.file_target) == ("astro", "A")


def test_gliovascular_edges_get_the_vasculature(load_edges):
    endfeet = _edge("endfeet", "vessels", "astro", "endfoot")
    config = load_edges(endfeet)
    assert "vessels" not in config.circuits
    assert config.edges[0].vasculature_path == "/vessels.h5"

    config = load_edges(endfeet, vasculature=False)
    assert config.edges[0].vasculature_path is None


def test_unhandled_edge_type_is_skipped(load_edges, caplog):
    config = load_edges(_edge("odd", type_="odd_type"))
    assert not config.edges
    assert "Unhandled synapse type: odd_type" in caplog.text
