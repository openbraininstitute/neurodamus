"""Regression tests for configuration/runtime boundaries and repeated runs."""

import json
from types import SimpleNamespace

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import CliOptions, ConfigurationError, SimulationConfig
from neurodamus.io.sonata_config import load_simulation_config
from neurodamus.node import Node


def simulation(**updates):
    contents = {
        "network": str(RINGTEST_DIR / "circuit_config.json"),
        "node_sets_file": str(RINGTEST_DIR / "nodesets.json"),
        "node_set": "Mosaic",
        "target_simulator": "NEURON",
        "run": {"random_seed": 1, "dt": 0.1, "tstop": 10},
    }
    contents.update(updates)
    return libsonata.SimulationConfig(json.dumps(contents), str(RINGTEST_DIR))


def test_loading_does_not_initialize_neuron(monkeypatch):
    def unexpected_init(**_kwargs):
        pytest.fail("loading must not initialize NEURON")

    monkeypatch.setattr(type(Nd), "init", lambda _self, **kwargs: unexpected_init(**kwargs))
    loaded = load_simulation_config(simulation())
    assert loaded.run.dt == pytest.approx(0.1)
    assert loaded.circuits["RingA"].engine is None


def test_invalid_configuration_does_not_initialize_neuron(monkeypatch):
    monkeypatch.setattr(type(Nd), "init", lambda _self, **_kwargs: pytest.fail("early init"))
    with pytest.raises(ConfigurationError, match="only compatible with CoreNEURON"):
        Node(simulation(), {"build_model": False})


def test_successive_initializations_restore_settings_and_globals(tmp_path):
    config = SimulationConfig(simulation(), {})
    original = Nd.init_depleted_ProbAMPANMDA_EMS
    previous_runtime = config.runtime
    previous_runtime.cell_requirements["A"] = {"property"}
    config = SimulationConfig(
        simulation(
            conditions={
                "randomize_gaba_rise_time": True,
                "mechanisms": {"ProbAMPANMDA_EMS": {"init_depleted": not bool(original)}},
            }
        ),
        {"dry_run": True, "output_path": str(tmp_path)},
    )
    assert config.runtime is not previous_runtime
    assert config.runtime.cell_requirements == {}
    assert config.settings.run.output_root == str(tmp_path)
    assert config.cli_options.dry_run
    assert Nd.init_depleted_ProbAMPANMDA_EMS == (not bool(original))
    assert Nd.h.randomize_Gaba_risetime == "True"
    config = SimulationConfig(simulation(), {})
    assert not config.cli_options.dry_run
    assert config.settings.run.output_root != str(tmp_path)
    assert Nd.init_depleted_ProbAMPANMDA_EMS == original
    assert Nd.h.randomize_Gaba_risetime == "False"
    assert config.runtime.default_neuron_dt == pytest.approx(0.025)


def test_nodes_own_distinct_settings_and_managers(tmp_path):
    first = Node(simulation(), {"output_path": str(tmp_path / "first")})
    second = Node(simulation(), {"output_path": str(tmp_path / "second")})
    assert first.config is not second.config
    assert first.config.runtime is not second.config.runtime
    assert first.core_config.output_root == str(tmp_path / "first")
    assert second.core_config.output_root == str(tmp_path / "second")
    assert first.target_manager.config is first.config
    assert second.circuits.global_manager.config is second.config
    first.config.settings.circuits["RingA"].target.nodeset_name = "cycle1"
    assert second.config.settings.circuits["RingA"].target.nodeset_name == "Mosaic"


def test_cli_options_have_one_representation():
    options = CliOptions(output_path="first")
    options.output_path = "second"
    assert vars(options)["output_path"] == "second"
    assert "_all" not in vars(options)
    assert "anything" in options.restrict_features


def test_each_edge_is_normalized_once_and_recurrent_edges_are_not_lost(monkeypatch):
    edges = ["first", "second", "third", "glia"]
    network = {
        "nodes": [{"nodes_file": "/nodes.h5", "populations": {"A": {"type": "biophysical"}}}],
        "edges": [
            {
                "edges_file": "/edges.h5",
                "populations": {
                    name: {"type": "synapse_astrocyte" if name == "glia" else "chemical"}
                    for name in edges
                },
            }
        ],
    }
    calls = []

    def edge_population(name):
        calls.append(name)
        return SimpleNamespace(source="astro" if name == "glia" else "A", target="A")

    circuit = SimpleNamespace(
        expanded_json=json.dumps({"networks": network}),
        node_sets_path=None,
        edge_population=edge_population,
        node_population_properties=lambda _name: SimpleNamespace(
            type="biophysical",
            morphologies_dir=None,
            biophysical_neuron_models_dir=None,
            alternate_morphology_formats={},
        ),
    )
    monkeypatch.setattr(
        "neurodamus.io.sonata_config.libsonata.CircuitConfig",
        SimpleNamespace(from_file=lambda _path: circuit),
    )
    adapter = load_simulation_config(simulation())
    inner = adapter.circuits["A"].inner_edge
    projections = adapter.projections
    assert inner.location.population == "first"
    assert [edge.location.population for edge in projections] == ["second", "third", "glia"]
    assert calls == edges
    glia = projections[-1]
    assert (glia.file_source, glia.file_target) == ("astro", "A")
    assert (glia.source, glia.destination) == ("A", "astro")
