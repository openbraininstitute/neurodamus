"""Tests for the boundary between configuration loading and runtime initialization."""

import json

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import CliOptions, ConfigurationError, SimConfig
from neurodamus.io.sonata_config import load_simulation_config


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


@pytest.fixture
def forbid_neuron_init(monkeypatch):
    def unexpected_init(*_args, **_kwargs):
        pytest.fail("NEURON must not be initialized")

    # init() is the explicit entry point, _init() is reached by using Nd.h or Nd.pc
    monkeypatch.setattr(type(Nd), "init", unexpected_init)
    monkeypatch.setattr(type(Nd), "_init", unexpected_init)


@pytest.mark.usefixtures("forbid_neuron_init")
def test_loading_does_not_initialize_neuron():
    loaded = load_simulation_config(simulation())
    assert loaded.run.dt == pytest.approx(0.1)
    assert "RingA" in loaded.circuits


@pytest.mark.usefixtures("forbid_neuron_init")
def test_init_does_not_initialize_neuron(tmp_path):
    SimConfig.init(simulation(), {"output_path": str(tmp_path)})
    assert SimConfig.use_neuron
    assert SimConfig.settings.run.output_root == str(tmp_path)
    assert SimConfig.runtime.rng_info is None


@pytest.mark.usefixtures("forbid_neuron_init")
def test_invalid_configuration_does_not_initialize_neuron(tmp_path):
    options = {"build_model": False, "output_path": str(tmp_path)}
    with pytest.raises(ConfigurationError, match="only compatible with CoreNEURON"):
        SimConfig.init(simulation(), options)


def test_cli_options_ignore_unknown_and_none():
    options = CliOptions.from_dict({"dry_run": True, "simulate_model": None, "use_color": False})
    assert options == CliOptions(
        dry_run=True,
        restrict_features=options.restrict_features,
        restrict_node_populations=options.restrict_node_populations,
    )
    assert "anything" in options.restrict_features
    assert CliOptions.from_dict(None).simulate_model


def test_initialize_runtime_applies_settings():
    SimConfig.init(simulation(), {})
    SimConfig.initialize_runtime()
    assert Nd.h.dt == pytest.approx(0.1)
    assert Nd.h.tstop == pytest.approx(10)
    assert "RingA" in SimConfig.settings.circuits


def test_successive_initializations_do_not_keep_settings(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    SimConfig.init(simulation(), {"dry_run": True, "output_path": str(first)})
    SimConfig.runtime.cell_requirements["RingA"] = {"property"}
    assert SimConfig.cli_options.dry_run
    assert SimConfig.settings.run.output_root == str(first)

    SimConfig.init(simulation(output={"output_dir": str(second)}), {})
    assert not SimConfig.cli_options.dry_run
    assert SimConfig.settings.run.output_root == str(second)
    assert SimConfig.runtime.cell_requirements == {}
