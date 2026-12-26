"""Tests for the boundary between configuration loading and runtime initialization."""

import json

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import (
    CliOptions,
    ConfigurationError,
    SimConfig,
    load_simulation_config,
)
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
    assert SimConfig.settings.output_root == str(tmp_path)
    assert SimConfig.runtime.rng_info is None


@pytest.mark.usefixtures("forbid_neuron_init")
def test_invalid_configuration_does_not_initialize_neuron(tmp_path):
    options = {"build_model": False, "output_path": str(tmp_path)}
    with pytest.raises(ConfigurationError, match="only compatible with CoreNEURON"):
        SimConfig.init(simulation(), options)


@pytest.mark.usefixtures("forbid_neuron_init")
@pytest.mark.parametrize(
    ("updates", "error"),
    [
        ({"delay": -1}, "delay must not be negative"),
        ({"random_seed": -1}, "random_seed must not be negative"),
        ({"module": "pulse", "amp_start": 1, "frequency": -1, "width": 1}, "frequency must not"),
        ({"module": "pulse", "amp_start": 1, "frequency": 1, "width": -1}, "width must not"),
        (
            {"module": "poisson", "input_type": "spikes", "rate": 1, "weight": 1},
            "unsupported module poisson",
        ),
    ],
)
def test_unsupported_stimulus(updates, error):
    stimulus = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "node_set": "RingA",
        "delay": 0,
        "duration": 10,
        "tau": 2,
        "mean": 0,
        "sigma": 1,
    }
    with pytest.raises(ConfigurationError, match=f"Stimulus noisy: {error}"):
        SimConfig.init(simulation(inputs={"noisy": stimulus | updates}), {})


@pytest.mark.usefixtures("forbid_neuron_init")
def test_synapse_replay_requires_node_set():
    replay = {
        "module": "synapse_replay",
        "input_type": "spikes",
        "compartment_set": "somas",
        "delay": 0,
        "duration": 10,
        "spike_file": "input_spikes.h5",
    }
    with pytest.raises(ConfigurationError, match="Stimulus spikes: synapse_replay requires a node"):
        SimConfig.init(simulation(inputs={"spikes": replay}), {})


def test_node_validates_before_loading_mechanisms(tmp_path, monkeypatch):
    def unexpected_init(*_args):
        pytest.fail("Mechanisms must not be loaded")

    monkeypatch.setattr(type(Nd), "_init", unexpected_init)
    log_file = tmp_path / "logs" / "run.log"
    config = simulation(output={"output_dir": str(tmp_path), "log_file": str(log_file)})
    with pytest.raises(ConfigurationError, match="only compatible with CoreNEURON"):
        Node(config, {"build_model": False})
    assert "Initializing Simulation Configuration and Validation" in log_file.read_text()


def test_settings_require_init():
    assert not SimConfig.is_loaded
    assert SimConfig.use_neuron
    with pytest.raises(RuntimeError, match=r"call SimConfig.init\(\) first"):
        _ = SimConfig.settings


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
