"""Tests for the typed population settings and how they are loaded from a SONATA circuit."""

import json
from types import SimpleNamespace

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.io.population_config import (
    ConnectionTypes,
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)
from neurodamus.io.sonata_config import SonataConfig, load_simulation_config


@pytest.mark.parametrize(
    "create_tmp_simulation_config",
    [{"simconfig_fixture": "ringtest_baseconfig"}],
    indirect=True,
)
def test_ringtest_population(create_tmp_simulation_config):
    config = load_simulation_config(create_tmp_simulation_config).circuits["RingA"]
    assert config == NodePopulationConfig(
        location=PopulationLocation(str(RINGTEST_DIR / "nodes_A.h5"), "RingA"),
        target=PopulationTarget("Mosaic", "RingA"),
        population_type="biophysical",
        morphologies_dir=str(RINGTEST_DIR / "morphologies/asc"),
        morphology_format="asc",
        models_dir=str(RINGTEST_DIR / "hoc"),
        inner_edge=EdgePopulationConfig(
            location=PopulationLocation(
                str(RINGTEST_DIR / "local_edges_A.h5"), "RingA__RingA__chemical"
            ),
            source="RingA",
            destination="RingA",
            connection_type=ConnectionTypes.Synaptic,
            file_source="RingA",
            file_target="RingA",
        ),
    )


def test_empty_population():
    config = NodePopulationConfig.empty()
    assert config.nodes_file is None
    assert config.name is None
    assert config.inner_edge is None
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
        nodes["B"] = "biophysical"
        networks = {"nodes": [{"populations": nodes}], "edges": [{"populations": list(edges)}]}
        circuit = SimpleNamespace(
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
        return SonataConfig(SimpleNamespace(network="/circuit_config.json", node_set="All"))

    return load


def test_only_the_first_recurrent_edge_is_inner_connectivity(load_edges):
    config = load_edges(
        _edge("gap", type_="electrical"), _edge("first"), _edge("second"), _edge("A__A__chemical")
    )
    assert config.Circuit["A"].inner_edge.location.population == "first"
    assert list(config.parsedProjections) == ["gap__A-A", "second__A-A", "A__A__chemical__A-A"]


def test_point_process_edge_can_be_inner_connectivity(load_edges):
    config = load_edges(_edge("points", type_="point_process"))
    assert config.Circuit["A"].inner_edge.connection_type == ConnectionTypes.PointProcess
    assert not config.parsedProjections


def test_neuroglial_edges_are_reversed(load_edges):
    config = load_edges(_edge("glia", "astro", "A", "synapse_astrocyte"))
    edge = config.parsedProjections["glia__astro-A"]
    assert (edge.source, edge.destination) == ("A", "astro")
    assert (edge.file_source, edge.file_target) == ("astro", "A")


def test_gliovascular_edges_get_the_vasculature(load_edges):
    endfeet = _edge("endfeet", "vessels", "astro", "endfoot")
    config = load_edges(endfeet)
    assert list(config.Circuit) == ["A", "astro", "B"]
    assert config.parsedProjections["endfeet__vessels-astro"].vasculature_path == "/vessels.h5"

    config = load_edges(endfeet, vasculature=False)
    assert config.parsedProjections["endfeet__vessels-astro"].vasculature_path is None


def test_unhandled_edge_type_is_skipped(load_edges, caplog):
    config = load_edges(_edge("odd", type_="odd_type"), _edge("gap", type_="electrical"))
    assert config.Circuit["A"].inner_edge is None
    assert list(config.parsedProjections) == ["gap__A-A"]
    assert "Unhandled synapse type: odd_type" in caplog.text
