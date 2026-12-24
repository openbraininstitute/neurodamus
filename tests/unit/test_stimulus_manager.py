"""Unit tests for StimulusManager to handle various stimulus types"""
import json
import logging
from types import SimpleNamespace

import libsonata
import numpy as np
import numpy.testing as npt
import pytest

from tests import utils
from tests.conftest import RINGTEST_DIR

import neurodamus.core.stimuli as st
import neurodamus.stimulus_manager as smng
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import ConfigurationError
from neurodamus.core.stimuli import SignalSource
from neurodamus.node import Neurodamus, Node

target_name = "RingA"
target_onecell = "RingA:oneCell"


def _input(params, node_set):
    config = {
        "run": {"random_seed": 1, "dt": 0.1, "tstop": 50},
        "inputs": {"test": {"node_set": node_set, **params}},
    }
    return libsonata.SimulationConfig(json.dumps(config), str(RINGTEST_DIR)).input("test")


def _invalid_input(params):
    """Exercise handler errors for combinations the SONATA parser may reject first."""
    values = dict(compartment_set=None, dt=0.25, reversal=0.0, random_seed=None,
                  relative_skew=0.5, mean=None)
    values.update(params)
    values["module"] = smng.Module.__members__[params["module"]]
    if "input_type" in params:
        values["input_type"] = smng.InputType.__members__[params["input_type"]]
    return SimpleNamespace(**values)


@pytest.fixture
def ringtest_stimulus_manager():
    n = Node(str(RINGTEST_DIR / "simulation_config.json"))
    n.load_targets()
    n.create_cells()
    # for testing certain stimuli, set dummy values to cell threshold_current and holding_current
    for cell in n.circuits.get_node_manager("RingA").cells:
        cell.setThreshold(66)
        cell.setHypAmp(88)
    return smng.StimulusManager(n._target_manager)


def test_linear(ringtest_stimulus_manager):
    """Linear Stimulus"""

    stim_info = {
        "module": "linear",
        "input_type": "current_clamp",
        "amp_start": 1.0,
        "amp_end": 10.0,
        "duration": 20,
        "delay": 5,
    }
    ringtest_stimulus_manager.interpret(target_name, _input(stim_info, target_name))
    assert len(ringtest_stimulus_manager._stimulus) == 1
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.Linear)
    assert len(stimulus.stimList) == 3
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    assert not signal_source._represents_physical_electrode
    npt.assert_allclose(signal_source.stim_vec, [0, 0, 1, 10, 0])
    npt.assert_allclose(signal_source.time_vec, [0, 5, 5, 25, 25])


def test_reletive_linear(ringtest_stimulus_manager):
    """RelativeLinear Stimulus"""

    target_name = "RingA"
    stim_info = {
        "module": "relative_linear",
        "input_type": "current_clamp",
        "percent_start": 10,
        "percent_end": 10.0,
        "duration": 10,
        "delay": 0,
    }
    ringtest_stimulus_manager.interpret(target_name, _input(stim_info, target_name))
    assert len(ringtest_stimulus_manager._stimulus) == 1
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.RelativeLinear)
    assert np.isclose(stimulus.amp_start, 6.6)
    assert np.isclose(stimulus.amp_end, 6.6)
    assert len(stimulus.stimList) == 3
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(signal_source.stim_vec, [0, 6.6, 6.6, 0])
    npt.assert_allclose(signal_source.time_vec, [0, 0, 10, 10])


def test_pulse(ringtest_stimulus_manager):
    """Pulse Stimulus"""

    stim_info = {
        "module": "pulse",
        "input_type": "current_clamp",
        "amp_start": 10,
        "frequency": 50.0,
        "width": 1,
        "duration": 50,
        "delay": 5,
        "represents_physical_electrode": True,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    assert len(ringtest_stimulus_manager._stimulus) == 1
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.Pulse)
    assert len(stimulus.stimList) == 1
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    assert signal_source._represents_physical_electrode
    npt.assert_allclose(
        signal_source.stim_vec,
        [0, 0, 10, 10, 0, 0, 10, 10, 0, 0, 10, 10, 0, 0],
    )
    npt.assert_allclose(
        signal_source.time_vec,
        [0, 5, 5, 6, 6, 25, 25, 26, 26, 45, 45, 46, 46, 55],
    )


def test_sinusoidal(ringtest_stimulus_manager):
    """Sinusoidal Stimulus"""

    stim_info = {
        "module": "sinusoidal",
        "input_type": "current_clamp",
        "amp_start": 1,
        "frequency": 10000,
        "duration": 0.1,
        "delay": 0,
        "dt": 0.025,
        "represents_physical_electrode": True,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.Sinusoidal)
    assert len(stimulus.stimList) == 1
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(signal_source.stim_vec, [0, 1, 0, -1, 0, 0], atol=1e-7)
    npt.assert_allclose(signal_source.time_vec, [0, 0.025, 0.05, 0.075, 0.1, 0.1])


def test_subthreshold(ringtest_stimulus_manager):
    """SubThreshold Stimulus"""

    stim_info = {
        "module": "subthreshold",
        "input_type": "current_clamp",
        "percent_less": 10,
        "duration": 10,
        "delay": 0,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.SubThreshold)
    assert np.isclose(stimulus.amp_start, 59.4)
    assert np.isclose(stimulus.amp_end, 59.4)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(signal_source.stim_vec, [0, 59.4, 59.4, 0])
    npt.assert_allclose(signal_source.time_vec, [0, 0, 10, 10])


def test_hyperpolarizing(ringtest_stimulus_manager):
    """Hyperpolarizing Stimulus"""

    stim_info = {
        "module": "hyperpolarizing",
        "input_type": "current_clamp",
        "duration": 10,
        "delay": 0,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.Hyperpolarizing)
    assert np.isclose(stimulus.amp_start, 88)
    assert np.isclose(stimulus.amp_end, 88)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(signal_source.stim_vec, [0, 88, 88, 0])
    npt.assert_allclose(signal_source.time_vec, [0, 0, 10, 10])


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "run": {"tstop": 10, "dt": 0.5},
                "inputs": {
                    "Stimulus": {
                        "module": "seclamp",
                        "input_type": "voltage_clamp",
                        "delay": 0.0,
                        "duration": 10,
                        "node_set": "RingA",
                        "voltage": 5.5,
                        "series_resistance": 0.1,
                    }
                },
            },
        }
    ],
    indirect=True,
)
def test_seclamp(create_tmp_simulation_config_file):
    """SECLamp Stimlus"""
    n = Neurodamus(create_tmp_simulation_config_file)
    stimulus = n.stim_manager._stimulus[0]
    assert isinstance(stimulus, smng.SEClamp)
    signal_source = stimulus.stimList[0]
    assert signal_source.hname() == "SEClamp[0]"
    assert np.isclose(signal_source.rs, 0.1)
    assert np.isclose(signal_source.dur1, 10)
    assert np.isclose(signal_source.amp1, 5.5)
    assert not stimulus.time_vec
    assert not stimulus.voltage_vec
    recorder = Nd.Vector()
    recorder.record(signal_source._ref_vc)
    Nd.finitialize()  # reinit for the recordings to be registered
    n.run()
    npt.assert_allclose(recorder, [5.5] * 21)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "run": {"tstop": 10, "dt": 0.5},
                "inputs": {
                    "Stimulus": {
                        "module": "seclamp",
                        "input_type": "voltage_clamp",
                        "delay": 0,
                        "duration": 10,
                        "node_set": "RingA",
                        "voltage": 5.5,
                        "series_resistance": 0.1,
                        "duration_levels": [1.1, 2.2, 3.3],
                        "voltage_levels": [10, 15, 20],
                    }
                },
            },
        }
    ],
    indirect=True,
)
def test_seclamp_levels(create_tmp_simulation_config_file):
    """SECLamp Stimlus with level lists"""
    n = Neurodamus(create_tmp_simulation_config_file)
    stimulus = n.stim_manager._stimulus[0]
    seclamp = stimulus.stimList[0]
    assert np.isclose(seclamp.rs, 0.1)
    assert np.isclose(seclamp.dur1, 10)
    assert np.isclose(seclamp.amp1, 5.5)
    npt.assert_allclose(stimulus.time_vec, [1.1, 3.3, 6.6])
    npt.assert_allclose(stimulus.voltage_vec, [10, 15, 20])
    recorder = Nd.Vector()
    recorder.record(seclamp._ref_vc)
    Nd.finitialize()  # reinit for the recordings to be registered
    n.run()
    npt.assert_allclose(
        recorder,
        [
            5.5,
            5.5,
            5.5,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
            15.0,
            15.0,
            15.0,
            15.0,
            15.0,
            15.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
        ],
    )


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "run": {"tstop": 10, "dt": 0.5},
                "inputs": {
                    "Stimulus": {
                        "module": "seclamp",
                        "input_type": "voltage_clamp",
                        "delay": 0,
                        "duration": 10,
                        "node_set": "RingA",
                        "voltage": 5.5,
                        "series_resistance": 0.1,
                        "duration_levels": [0, 1.1, 2.2, 3.3],
                        "voltage_levels": [9, 10, 15, 20],
                    }
                },
            },
        }
    ],
    indirect=True,
)
def test_seclamp_override_initial_voltage(create_tmp_simulation_config_file):
    """SECLamp Stimlus with level lists, the initial voltage is overriden by the lists"""
    n = Neurodamus(create_tmp_simulation_config_file)
    stimulus = n.stim_manager._stimulus[0]
    seclamp = stimulus.stimList[0]
    assert np.isclose(seclamp.rs, 0.1)
    assert np.isclose(seclamp.dur1, 10)
    assert np.isclose(seclamp.amp1, 9)
    npt.assert_allclose(stimulus.time_vec, [0, 1.1, 3.3, 6.6])
    npt.assert_allclose(stimulus.voltage_vec, [9, 10, 15, 20])
    recorder = Nd.Vector()
    recorder.record(seclamp._ref_vc)
    Nd.finitialize()  # reinit for the recordings to be registered
    n.run()
    npt.assert_allclose(
        recorder,
        [
            9,
            9,
            9,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
            15.0,
            15.0,
            15.0,
            15.0,
            15.0,
            15.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
        ],
    )


def test_noise(ringtest_stimulus_manager):
    """Test two Noise stimulus settings, one is Mean, the other is MeanPercent"""

    # Mean
    stim_info1 = {
        "module": "noise",
        "input_type": "current_clamp",
        "mean": 5.0,
        "variance": 0.1,
        "duration": 5,
        "delay": 1,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info1, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.Noise)
    assert np.isclose(stimulus.mean, 5)
    assert np.isclose(stimulus.var, 0.1)
    assert np.isclose(stimulus.dt, 0.5)  # no Dt in SONATA spec for noise, so always default 0.5
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [
            0,
            0,
            4.881986,
            5.089319,
            4.790715,
            5.095573,
            5.490706,
            5.18951,
            5.373385,
            5.192794,
            5.219076,
            5.072542,
            5.301134,
            0,
        ],
    )
    npt.assert_allclose(
        signal_source.time_vec, [0, 1, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6]
    )

    # MeanPercent
    stim_info2 = {
        "module": "noise",
        "input_type": "current_clamp",
        "mean_percent": 10,
        "variance": 0.1,
        "duration": 5,
        "delay": 1,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info2, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    assert isinstance(stimulus, smng.Noise)
    assert np.isclose(stimulus.mean, 6.6)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [
            0,
            0,
            6.581311,
            6.899133,
            7.000418,
            6.623692,
            6.859104,
            6.43775,
            6.369685,
            6.825659,
            6.487686,
            6.438033,
            6.957322,
            0,
        ],
    )
    npt.assert_allclose(
        signal_source.time_vec, [0, 1, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6]
    )


def test_shot_noise(ringtest_stimulus_manager):
    """Test ShotNoise Current and Conductance Modes"""

    # Current Mode
    stim_info = {
        "module": "shot_noise",
        "input_type": "current_clamp",
        "duration": 4,
        "delay": 1,
        "dt": 0.5,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "amp_mean": 20,
        "amp_var": 10,
        "rate": 1000,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.ShotNoise)
    assert np.isclose(stimulus.amp_mean, 20)
    assert np.isclose(stimulus.amp_var, 10)
    assert np.isclose(stimulus.rate, 1000)
    assert stimulus.seed is None
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [0, 0, 0, 0, 0, 0, 15.809228, 5.922412, 2.179451, 0.80178, 16.902339, 0],
        atol=1e-6,
    )
    npt.assert_allclose(signal_source.time_vec, [0, 1, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5])

    # Conductance Mode
    stim_info["input_type"] = "conductance"
    stim_info["random_seed"] = 1234
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    assert np.isclose(stimulus.seed, 1234)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.ConductanceSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [
            0,
            0,
            0,
            0,
            0,
            11.314508,
            4.238611,
            1.559812,
            0.573826,
            13.855738,
            5.189178,
            0,
        ],
        atol=1e-6,
    )
    npt.assert_allclose(signal_source.time_vec, [0, 1, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5])


def test_relative_shot_noise(ringtest_stimulus_manager):
    """Test RelativeShotNoise Current and Conductance Modes"""

    # Current Mode
    stim_info = {
        "module": "relative_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean_percent": 20,
        "sd_percent": 0.5,
        "relative_skew": 0.1,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.RelativeShotNoise)
    assert np.isclose(stimulus.amp_mean, 0.011917)
    assert np.isclose(stimulus.amp_var, 1.57793e-5)
    assert np.isclose(stimulus.rate, 1481481.48)
    assert np.isclose(stimulus.rel_skew, 0.1)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [
            0,
            0,
            0,
            2.244623,
            5.828031,
            8.581348,
            9.838848,
            10.419317,
            11.512229,
            11.929373,
            0,
        ],
        atol=1e-6,
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2])

    # Conductance Mode, cell must contain attribute input_resistance
    stim_info["input_type"] = "conductance"
    with pytest.raises(AttributeError, match="input_resistance"):
        ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    # add dummy "input_resistance" in the target cell, try again
    cell_manager = ringtest_stimulus_manager._target_manager._cell_manager
    cell = cell_manager.get_cell(1)
    cell.extra_attrs["input_resistance"] = 0.01
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    assert np.isclose(stimulus.amp_mean, 0.01805599)
    assert np.isclose(stimulus.amp_var, 3.62243e-05)
    assert np.isclose(stimulus.rate, 1481481.48)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.ConductanceSource)
    npt.assert_allclose(
        signal_source.stim_vec,
        [
            0,
            0,
            0,
            3.020382,
            8.752334,
            12.78625,
            15.184817,
            16.831108,
            16.9444,
            17.017716,
            0,
        ],
        atol=1e-6,
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2])


def test_absolute_shot_noise(ringtest_stimulus_manager):
    """Test AbsoluteShotNoise Current and Conductance Modes"""

    # Current Mode
    stim_info = {
        "module": "absolute_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean": 10,
        "sigma": 1,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.AbsoluteShotNoise)
    assert np.isclose(stimulus.amp_mean, 0.08024884)
    assert np.isclose(stimulus.amp_var, 0.0064399)
    assert np.isclose(stimulus.rate, 166666.67)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0, 0, 0, 2.987401, 5.837131, 7.698501, 0], atol=1e-6
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])

    # Conductance Mode
    stim_info["input_type"] = "conductance"
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.ConductanceSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0, 0, 0, 1.961163, 4.489483, 7.321958, 0], atol=1e-6
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])


def test_ornstein_uhlenbeck(ringtest_stimulus_manager):
    """Test OrnsteinUhlenbeck Current and Conductance Modes"""

    # Current Mode
    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean": 10,
        "sigma": 1,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.OrnsteinUhlenbeck)
    assert np.isclose(stimulus.tau, 2.7)
    assert stimulus.seed is None
    assert np.isclose(stimulus.mean, 10)
    assert np.isclose(stimulus.sigma, 1)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0, 10, 10.847061, 11.000316, 10.01365, 9.830591, 0], atol=1e-6
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])

    # Conductance Mode
    stim_info["input_type"] = "conductance"
    stim_info["random_seed"] = 1234
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    assert np.isclose(stimulus.tau, 2.7)
    assert np.isclose(stimulus.seed, 1234)
    assert np.isclose(stimulus.mean, 10)
    assert np.isclose(stimulus.sigma, 1)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.ConductanceSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0.1, 10, 9.637036, 9.793568, 10.338998, 10.374755, 0.1], atol=1e-6
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])


def test_relative_ornstein_uhlenbeck(ringtest_stimulus_manager):
    """Test RelativeOrnsteinUhlenbeck Current and Conductance Modes"""

    # Current Mode
    stim_info = {
        "module": "relative_ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean_percent": 10,
        "sd_percent": 1,
        "random_seed": 5678,
    }
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[0]
    assert isinstance(stimulus, smng.RelativeOrnsteinUhlenbeck)
    assert np.isclose(stimulus.tau, 2.7)
    assert np.isclose(stimulus.seed, 5678)
    assert np.isclose(stimulus.mean, 6.6)
    assert np.isclose(stimulus.sigma, 0.66)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.CurrentSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0.0, 6.6, 6.168779, 6.035724, 6.643255, 6.56104, 0.0]
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])

    # Conductance Mode, cell must contain attribute input_resistance
    stim_info["input_type"] = "conductance"
    with pytest.raises(AttributeError, match="input_resistance"):
        ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    # add dummy "input_resistance" in the target cell, try again
    cell_manager = ringtest_stimulus_manager._target_manager._cell_manager
    cell = cell_manager.get_cell(1)
    cell.extra_attrs["input_resistance"] = 0.02
    ringtest_stimulus_manager.interpret(target_onecell, _input(stim_info, target_onecell))
    stimulus = ringtest_stimulus_manager._stimulus[1]
    assert np.isclose(stimulus.tau, 2.7)
    assert np.isclose(stimulus.mean, 5)
    assert np.isclose(stimulus.sigma, 0.5)
    signal_source = stimulus.stimList[0]
    assert isinstance(signal_source, st.ConductanceSource)
    npt.assert_allclose(
        signal_source.stim_vec, [0.1, 5, 4.839424, 5.020966, 5.083812, 4.941851, 0.1]
    )
    npt.assert_allclose(signal_source.time_vec, [0, 0, 0.5, 1.0, 1.5, 2, 2])


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig"}],
    indirect=True,
)
def test_current_replay(create_tmp_simulation_config_file, tmp_path):
    path = tmp_path / "sin.h5"

    ss = SignalSource().add_sin(amp=1.0, total_duration=20.0, freq=10.0, step=0.1)
    times = np.asarray(ss.time_vec.as_numpy(), dtype=np.float32)
    data = np.asarray(ss.stim_vec.as_numpy(), dtype=np.float32)
    utils.write_single_compartment_report(path, times, [data], population="RingA", node_ids=[0])

    replay_stim = {
        "module": "replay",
        "input_type": "current_clamp",
        "duration": 5.0 + 20.5,
        "delay": 0.0,
        "path": str(path),
        "represents_physical_electrode": True,
        "interpolate": True,
    }

    nd_replay = Neurodamus(create_tmp_simulation_config_file)
    replay_manager = smng.StimulusManager(nd_replay._target_manager)
    replay_manager.interpret("RingA_Cell0", _input(replay_stim, "RingA_Cell0"))
    replay_source = replay_manager._stimulus[0].stimList[0]
    replay_clamp = next(iter(replay_source._clamps)).clamp

    replay_t = Nd.Vector()
    replay_i = Nd.Vector()
    replay_t.record(Nd._ref_t)
    replay_i.record(replay_clamp._ref_amp)

    Nd.finitialize()
    nd_replay.run()

    # the `times` (and therefore `data`) can have multiple values for the same timestemp
    # thus, at len(times), the same value is used twice make the signal return
    # to 0 at the end, from NEURON: `Note that if there are discontinuities in
    # the function itself, then tvec should have adjacent elements with the
    # same time value.`
    # (https://www.neuronsimulator.org/en/9.0.0/progref/programming/math/vector.html#Vector.play)
    # unfortunately, the SONATA report format can't duplicate the times, so
    # there is a small inconsistency at the end point
    stim_len = len(times) - 1
    res = replay_i.as_numpy()[:stim_len].astype(np.float32)

    npt.assert_allclose(replay_t.as_numpy()[:stim_len].astype(np.float32), times[:stim_len])

    # the endpoint discontinuity means the last two points are averaged
    npt.assert_allclose(res[:stim_len - 1], data.reshape(-1)[:stim_len - 1], rtol=1e-6, atol=1e-8)


def test_error_unknown_pattern(ringtest_stimulus_manager):
    stim_info = {
        "module": "poisson",
    }
    with pytest.raises(ConfigurationError, match="No implementation for Stimulus poisson"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_ornsteinuhlenbeck(ringtest_stimulus_manager):
    """Test various checks on OrnsteinUhlenbeck parameters"""
    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "tau": 2.7,
        "reversal": 0.1,
        "mean": 10,
        "sigma": 1,
        "dt": -1,
    }
    with pytest.raises(Exception, match="OrnsteinUhlenbeck time-step must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "voltage_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean": 10,
        "sigma": 1,
    }
    with pytest.raises(
        Exception, match="OrnsteinUhlenbeck must be used with mode Current or Conductance"
    ):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": -2.7,
        "reversal": 0.1,
        "mean": 10,
        "sigma": 1,
    }
    with pytest.raises(Exception, match="OrnsteinUhlenbeck relaxation time must be non-negative"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean": 10,
        "sigma": -1,
    }
    with pytest.raises(Exception, match="OrnsteinUhlenbeck standard deviation must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_relative_ornsteinuhlenbeck(ringtest_stimulus_manager):
    """Test various checks on RelativeOrnsteinUhlenbeck parameters"""

    stim_info = {
        "module": "relative_ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean_percent": 10,
        "sd_percent": -1,
        "random_seed": 5678,
    }
    with pytest.raises(
        Exception, match="RelativeOrnsteinUhlenbeck standard deviation must be positive"
    ):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_sinusoidal(ringtest_stimulus_manager):
    """Test various checks on Sinusoidal parameters"""

    stim_info = {
        "module": "sinusoidal",
        "input_type": "current_clamp",
        "amp_start": 20,
        "frequency": 1 / (2 * np.pi),
        "duration": 10,
        "delay": 0,
        "dt": -1,
    }
    with pytest.raises(Exception, match="Sinusoidal time-step must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_noise(ringtest_stimulus_manager):
    """Test various checks on Noise parameters"""

    stim_info = {
        "module": "noise",
        "input_type": "current_clamp",
        "mean": 5.0,
        "variance": 0.1,
        "duration": 5,
        "delay": 1,
        "dt": -1,
    }
    with pytest.raises(Exception, match="Noise time-step must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "noise",
        "input_type": "current_clamp",
        "mean": 5.0,
        "variance": -0.1,
        "duration": 5,
        "delay": 1,
        "dt": 1,
    }
    with pytest.raises(Exception, match="Noise variance must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "noise",
        "input_type": "current_clamp",
        "mean_percent": 5.0,
        "variance": -0.1,
        "duration": 5,
        "delay": 1,
        "dt": 1,
    }
    with pytest.raises(Exception, match="Noise variance percent must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_shotnoise(ringtest_stimulus_manager):
    """Test various checks on ShotNoise parameters"""

    stim_info = {
        "module": "shot_noise",
        "input_type": "current_clamp",
        "duration": 4,
        "delay": 1,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "amp_mean": 20,
        "amp_var": 10,
        "rate": 1000,
        "dt": -1,
    }
    with pytest.raises(Exception, match="ShotNoise time-step must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "shot_noise",
        "input_type": "voltage_clamp",
        "duration": 4,
        "delay": 1,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "amp_mean": 20,
        "amp_var": 10,
        "rate": 1000,
        "dt": -1,
    }
    with pytest.raises(Exception, match="ShotNoise must be used with mode Current or Conductance"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "shot_noise",
        "input_type": "current_clamp",
        "duration": 4,
        "delay": 1,
        "rise_time": 0.5,
        "decay_time": 0.1,
        "amp_mean": 20,
        "amp_var": 10,
        "rate": 1000,
    }
    with pytest.raises(
        Exception, match="ShotNoise bi-exponential rise time must be smaller than decay time"
    ):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "shot_noise",
        "input_type": "current_clamp",
        "duration": 4,
        "delay": 1,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "amp_mean": 0,
        "amp_var": 10,
        "rate": 1000,
    }
    with pytest.raises(Exception, match="ShotNoise amplitude mean must be non-zero"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "shot_noise",
        "input_type": "current_clamp",
        "duration": 4,
        "delay": 1,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "amp_mean": 20,
        "amp_var": -10,
        "rate": 1000,
    }
    with pytest.raises(Exception, match="ShotNoise amplitude variance must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_relative_shotnoise(ringtest_stimulus_manager):
    """Test various checks on RelativeShotNoise parameters"""

    stim_info = {
        "module": "relative_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean_percent": 20,
        "sd_percent": -0.5,
    }
    with pytest.raises(Exception, match="RelativeShotNoise stdev percent must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "relative_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean_percent": 20,
        "sd_percent": 0.5,
        "relative_skew": 1.5,
    }
    with pytest.raises(Exception, match=r"RelativeShotNoise relative skewness must be in \[0,1\]"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_error_absolute_shot_noise(ringtest_stimulus_manager):
    """Test various checks on AbsoluteShotNoise parameters"""

    stim_info = {
        "module": "absolute_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean": 10,
        "sigma": -1,
    }
    with pytest.raises(Exception, match="AbsoluteShotNoise stdev must be positive"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))

    stim_info = {
        "module": "absolute_shot_noise",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "rise_time": 0.1,
        "decay_time": 0.5,
        "mean": 10,
        "sigma": 1,
        "relative_skew": 1.5,
    }
    with pytest.raises(Exception, match=r"AbsoluteShotNoise relative skewness must be in \[0,1\]"):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))


def test_warning_ornsteinuhlenbeck(caplog, ringtest_stimulus_manager):
    """Warning on negativte mean + abs(mean)<2*sigma"""

    stim_info = {
        "module": "ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean": -10,
        "sigma": 1,
    }
    with caplog.at_level(logging.WARNING):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))
        assert "OrnsteinUhlenbeck signal is mostly zero" in caplog.text


def test_warning_relative_ornsteinuhlenbeck(caplog, ringtest_stimulus_manager):
    """Warning on negativte mean + abs(mean)<2*sigma"""

    stim_info = {
        "module": "relative_ornstein_uhlenbeck",
        "input_type": "current_clamp",
        "duration": 2,
        "delay": 0,
        "dt": 0.5,
        "tau": 2.7,
        "reversal": 0.1,
        "mean_percent": -10,
        "sd_percent": 1,
    }
    with caplog.at_level(logging.WARNING):
        ringtest_stimulus_manager.interpret(target_onecell, _invalid_input(stim_info))
        assert "RelativeOrnsteinUhlenbeck signal is mostly zero" in caplog.text
