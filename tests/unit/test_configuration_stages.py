"""Regression tests for configuration/runtime boundaries and repeated runs."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus import apply_cli_overrides, resolve_simulation_config
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import ConfigurationError
from neurodamus.core.simulation_runtime import SimulationRuntime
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


@pytest.mark.parametrize("simulator", ["NEURON", "CORENEURON"])
def test_resolve_and_plan_without_simulator(tmp_path, simulator):
    # pytest fixtures and other tests can already have initialized NEURON.
    program = """
import logging
import sys
from pathlib import Path
import libsonata
from neurodamus.core import MPI, NeuronWrapper
from neurodamus.core.configuration import resolve_simulation_config
from neurodamus.core.simulation_runtime import SimulationRuntime

path = Path(sys.argv[1])
options = {"simulator": sys.argv[2], "output_path": str(Path.cwd() / "output")}
handlers = list(logging.root.handlers)
for source in (path, libsonata.SimulationConfig.from_file(str(path))):
    config = resolve_simulation_config(source, options)
    assert config.settings.run.simulator.name == sys.argv[2]
    assert config.settings.run.output_root == options["output_path"]
    assert config.settings.circuits["RingA"].engine.__name__ == "METypeEngine"
    plan = config.connectivity_plan()
    assert [step.circuit.name for step in plan.inner] == ["RingA", "RingB"]
    assert plan.projections
    runtime = SimulationRuntime(config)
    assert runtime.pc is runtime.rng_info is None
    assert "neuron" not in sys.modules
    assert MPI._pc is None and NeuronWrapper._h is None
    assert logging.root.handlers == handlers
"""
    subprocess.run(
        [sys.executable, "-c", program, str(RINGTEST_DIR / "simulation_config.json"), simulator],
        check=True,
        cwd=tmp_path,
    )
    assert not list(tmp_path.iterdir())


def test_invalid_configuration_does_not_initialize_neuron(monkeypatch):
    monkeypatch.setattr(type(Nd), "init", lambda _self, **_kwargs: pytest.fail("early init"))
    with pytest.raises(ConfigurationError, match="only compatible with CoreNEURON"):
        Node(simulation(), {"build_model": False})


def test_successive_initializations_restore_settings_and_globals(tmp_path):
    config = resolve_simulation_config(simulation(), {})
    previous_runtime = SimulationRuntime(config)
    previous_runtime.initialize()
    original = Nd.init_depleted_ProbAMPANMDA_EMS
    previous_runtime.cell_requirements["A"] = {"property"}
    config = resolve_simulation_config(
        simulation(
            conditions={
                "randomize_gaba_rise_time": True,
                "mechanisms": {"ProbAMPANMDA_EMS": {"init_depleted": not bool(original)}},
            }
        ),
        {"dry_run": True, "output_path": str(tmp_path)},
    )
    runtime = SimulationRuntime(config)
    assert runtime is not previous_runtime
    assert runtime.cell_requirements == {}
    assert config.settings.run.output_root == str(tmp_path)
    assert config.cli_options.dry_run
    assert Nd.init_depleted_ProbAMPANMDA_EMS == original
    runtime.initialize()
    with pytest.raises(RuntimeError, match="already initialized"):
        runtime.initialize()
    assert Nd.init_depleted_ProbAMPANMDA_EMS == (not bool(original))
    assert Nd.h.randomize_Gaba_risetime == "True"
    config = resolve_simulation_config(simulation(), {})
    assert not config.cli_options.dry_run
    assert config.settings.run.output_root != str(tmp_path)
    assert Nd.h.randomize_Gaba_risetime == "True"
    SimulationRuntime(config).initialize()
    assert Nd.init_depleted_ProbAMPANMDA_EMS == original
    assert Nd.h.randomize_Gaba_risetime == "False"
    assert config.execution.default_neuron_dt == pytest.approx(0.025)


def test_nodes_own_distinct_settings_and_managers(tmp_path):
    first = Node(simulation(), {"output_path": str(tmp_path / "first")})
    second = Node(simulation(), {"output_path": str(tmp_path / "second")})
    assert first.config is not second.config
    assert first.config.execution is not second.config.execution
    assert first.core_config.output_root == str(tmp_path / "first")
    assert second.core_config.output_root == str(tmp_path / "second")
    assert first.target_manager.config is first.config
    assert second.circuits.global_manager.config is second.config
    first.runtime.set_cycle_targets({"RingA": "cycle1"})
    assert first.runtime.circuits["RingA"].target.nodeset_name == "cycle1"
    assert first.config.settings.circuits["RingA"].target.nodeset_name == "Mosaic"
    assert second.config.settings.circuits["RingA"].target.nodeset_name == "Mosaic"


def test_cli_overrides_return_frozen_snapshots(tmp_path):
    base = resolve_simulation_config(simulation(), {"dry_run": True, "keep_axon": True})
    original_output = base.settings.run.output_root
    overrides = {
        "output_path": str(tmp_path),
        "simulator": "CORENEURON",
        "dry_run": False,
        "report_buffer_size": 64,
        "restrict_node_populations": ["RingA"],
    }
    updated = apply_cli_overrides(base, overrides)
    assert type(updated) is type(base)
    assert updated is not base
    assert base.use_neuron
    assert updated.use_coreneuron
    assert base.cli_options.dry_run
    assert not updated.cli_options.dry_run
    assert updated.cli_options.keep_axon
    assert updated.execution.report_buffer_size == 64
    assert updated.settings.run.output_root == str(tmp_path)
    assert base.settings.run.output_root == original_output
    assert "anything" in base.cli_options.restrict_features
    overrides["restrict_node_populations"].append("RingB")
    assert updated.cli_options.restrict_node_populations == {"RingA"}
    with pytest.raises(FrozenInstanceError):
        updated.cli_options.dry_run = True
    with pytest.raises(FrozenInstanceError):
        updated.settings.run.output_root = "changed"
    with pytest.raises(FrozenInstanceError):
        updated.execution.report_buffer_size = 2
    with pytest.raises(FrozenInstanceError):
        updated.settings = base.settings
    with pytest.raises(ConfigurationError, match="Report buffer size"):
        apply_cli_overrides(updated, {"report_buffer_size": 0, "keep_axon": False})
    assert updated.settings.circuits["RingA"].detailed_axon
    chained = apply_cli_overrides(updated, {"keep_axon": False, "simulator": "NEURON"})
    assert chained.use_neuron
    assert not chained.execution.delete_corenrn_data
    assert not chained.settings.circuits["RingA"].detailed_axon
    assert updated.settings.circuits["RingA"].detailed_axon
    assert chained.execution.report_buffer_size == 64


@pytest.mark.parametrize("field", ["delay", "random_seed"])
def test_negative_stimulus_values_fail_during_resolution(field):
    stimulus = {
        "input_type": "current_clamp",
        "module": "ornstein_uhlenbeck",
        "node_set": "RingA",
        "delay": 0,
        "duration": 10,
        "tau": 2,
        "mean": 0,
        "sigma": 1,
    }
    stimulus[field] = -1
    with pytest.raises(ConfigurationError, match=f"Stimulus noisy: {field}"):
        resolve_simulation_config(simulation(inputs={"noisy": stimulus}))


def test_node_accepts_snapshot_without_mutating_it(tmp_path):
    base = resolve_simulation_config(simulation(), {"keep_axon": True, "use_color": False})
    node = Node(base, {"output_path": str(tmp_path), "dump_cell_state": "2-4"})
    assert node.config.settings.run.output_root == str(tmp_path)
    assert base.settings.run.output_root != str(tmp_path)
    assert node.config.settings.circuits["RingA"].detailed_axon
    assert node._dump_cell_state_gids == [2, 3, 4]
    assert base.cli_options.dump_cell_state is None
    node.runtime.set_cycle_targets({"RingA": "cycle2"})
    assert node.runtime.circuits["RingA"].target.nodeset_name == "cycle2"
    node.runtime.set_cycle_targets({"RingB": "cycle3"})
    assert node.runtime.circuits["RingA"].target.nodeset_name == "Mosaic"
    assert node.runtime.circuits["RingB"].target.nodeset_name == "cycle3"
    assert base.settings.circuits["RingA"].target.nodeset_name == "Mosaic"


def test_frozen_collections_and_runtime_connections():
    config = resolve_simulation_config(
        simulation(
            connection_overrides=[
                {
                    "name": "rule",
                    "source": "RingA",
                    "target": "RingB",
                    "weight": 0.7,
                    "spont_minis": 5,
                    "synapse_configure": "%s.e_GABAA = -82.0",
                }
            ]
        ),
        {"restrict_features": []},
    )
    settings = config.settings
    (rule,) = settings.connections
    with pytest.raises(FrozenInstanceError):
        rule.weight = 1
    with pytest.raises(FrozenInstanceError):
        settings.circuits["RingA"].models_dir = "different"
    for mapping in (settings.circuits, settings.reports, settings.beta_features):
        with pytest.raises(TypeError):
            mapping["new"] = None
    for sequence in (settings.connections, settings.projections, settings.modifications):
        assert isinstance(sequence, tuple)

    runtime = SimulationRuntime(config)
    runtime.resolve_connections({None: "first"})
    assert runtime.connections[0].source == "first:RingA"
    assert runtime.connections[0].spont_minis is None
    assert runtime.connections[0].synapse_configure is None
    runtime.resolve_connections({None: "second"})
    assert runtime.connections[0].source == "second:RingA"
    assert rule.source == "RingA"
    assert rule.spont_minis == 5
    assert rule.synapse_configure == "%s.e_GABAA = -82.0"


def test_snapshot_detaches_nested_collections():
    source = resolve_simulation_config(simulation()).settings
    features = {"nested": {"items": [1, 2]}}
    circuits = dict(source.circuits)
    snapshot = replace(source, beta_features=features, circuits=circuits)
    features["nested"]["items"].append(3)
    circuits.clear()
    assert snapshot.beta_features["nested"]["items"] == (1, 2)
    assert "RingA" in snapshot.circuits
    with pytest.raises(TypeError):
        snapshot.beta_features["nested"]["items"] = ()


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
