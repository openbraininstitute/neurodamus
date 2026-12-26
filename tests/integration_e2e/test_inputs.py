import json
import subprocess
from pathlib import Path

import libsonata
import numpy as np
import pytest

from tests import utils
from tests.conftest import SIM_DIR

import neurodamus.core.stimuli as st


_L5_5CELLS_CIRCUIT = SIM_DIR / "sscx-v7-plasticity/sub_L5_5cells/circuit_config.json"

_ACTIVE_STIMULI = [
    ("linear", {"module": "linear", "amp_start": 0.1, "amp_end": 0.4}),
    ("relative-linear", {"module": "relative_linear", "percent_start": 20, "percent_end": 80}),
    ("hyperpolarizing", {"module": "hyperpolarizing"}),
    ("ou-white-noise", {"module": "ornstein_uhlenbeck", "tau": 0, "sigma": 0.02, "mean": 0.1}),
    ("ou-negative-mean", {"module": "ornstein_uhlenbeck", "tau": 2, "sigma": 0.01,
                          "mean": -0.1}),
    ("relative-ou-negative-mean", {"module": "relative_ornstein_uhlenbeck", "tau": 2,
                                   "sd_percent": 10, "mean_percent": -100}),
    ("subthreshold", {"module": "subthreshold", "percent_less": 20}),
    ("sinusoidal", {"module": "sinusoidal", "amp_start": 0.3, "frequency": 100, "dt": 0.1}),
    ("noise", {"module": "noise", "mean": 0.1, "variance": 0.01}),
    ("relative-noise", {"module": "noise", "mean_percent": 20, "variance": 10}),
    *[
        (f"{name}-{mode}", {"module": module, "input_type": mode, **parameters})
        for mode in ["current_clamp", "conductance"]
        for name, module, parameters in [
            ("ou", "ornstein_uhlenbeck", {"mean": 0.1, "sigma": 0.02, "tau": 2}),
            ("relative-ou", "relative_ornstein_uhlenbeck",
             {"mean_percent": 20, "sd_percent": 10, "tau": 2}),
            ("shot-noise", "shot_noise", {"rate": 1000, "amp_mean": 0.1, "amp_var": 0.01,
                                          "rise_time": 0.2, "decay_time": 2}),
            ("absolute-shot-noise", "absolute_shot_noise",
             {"mean": 0.1, "sigma": 0.05, "rise_time": 0.2, "decay_time": 2}),
            ("relative-shot-noise", "relative_shot_noise",
             {"mean_percent": 20, "sd_percent": 10, "rise_time": 0.2, "decay_time": 2}),
        ]
    ],
    ("seclamp", {"module": "seclamp", "input_type": "voltage_clamp", "voltage": -50,
                 "series_resistance": 0.01, "delay": 0}),
]

_NOOP_STIMULI = [
    ("linear-zero-amplitude", {"module": "linear", "amp_start": 0, "amp_end": 0}),
    ("relative-linear-zero-percent", {"module": "relative_linear", "percent_start": 0,
                                      "percent_end": 0}),
    ("pulse-zero-frequency", {"module": "pulse", "amp_start": 0.1, "frequency": 0,
                              "width": 1}),
    ("sinusoidal-zero-frequency", {"module": "sinusoidal", "amp_start": 0.1, "frequency": 0}),
    ("shot-noise-zero-duration", {"module": "shot_noise", "rate": 100, "amp_mean": 0.1,
                                  "amp_var": 0.01, "rise_time": 0.2, "decay_time": 2,
                                  "duration": 0}),
    ("shot-noise-zero-rate", {"module": "shot_noise", "rate": 0, "amp_mean": 0.1,
                              "amp_var": 0.01, "rise_time": 0.2, "decay_time": 2}),
    ("relative-shot-noise-zero-mean", {"module": "relative_shot_noise", "mean_percent": 0,
                                       "sd_percent": 10, "rise_time": 0.2, "decay_time": 2}),
]


def _stimulus_config(stimulus):
    """A 30 ms NEURON run with `stimulus` applied from 5 to 25 ms and a soma voltage report."""
    # Relative conductance inputs scale by input resistance, which Mini5 nodes lack.
    relative_conductance = (stimulus.get("input_type") == "conductance"
                            and stimulus["module"].startswith("relative_"))
    target = "L5_5cells" if relative_conductance else "Mini5"
    extra_config = {
        "target_simulator": "NEURON",
        "node_set": target,
        "run": {"tstop": 30},
        "inputs": {"override_field": True, "stimulus": {
            "input_type": "current_clamp", "node_set": target,
            "delay": 5, "duration": 20, **stimulus,
        }},
        "reports": {"override_field": True, "voltage": {
            "type": "compartment", "cells": target, "variable_name": "v",
            "sections": "soma", "dt": 0.1, "start_time": 0, "end_time": 30,
        }},
        "output": {"output_dir": "stimulated"},
    }
    if relative_conductance:
        extra_config["network"] = str(_L5_5CELLS_CIRCUIT)
    return {"simconfig_fixture": "v5_sonata_config", "extra_config": extra_config}


def _rerun(run_neurodamus, config_file, output_dir, edit):
    """Apply `edit` to the config, rerun it into `output_dir`, and return its voltage report."""
    config_file = Path(config_file)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    edit(config)
    config["output"]["output_dir"] = output_dir
    config_file.write_text(json.dumps(config), encoding="utf-8")
    run_neurodamus(config_file)
    return utils.ReportReader(config_file.parent / output_dir / "voltage.h5")


def _run_control(run_neurodamus, config_file):
    return _rerun(run_neurodamus, config_file, "control", lambda config: config.pop("inputs"))


def _assert_finite(report):
    assert report.populations
    for _, data in report.populations.values():
        assert data.size
        assert np.isfinite(data.to_numpy()).all()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, changes_voltage",
    [pytest.param(_stimulus_config(stimulus), True, id=name)
     for name, stimulus in _ACTIVE_STIMULI]
    + [pytest.param(_stimulus_config(stimulus), False, id=name)
       for name, stimulus in _NOOP_STIMULI],
    indirect=["create_tmp_simulation_config_file"],
)
def test_configured_stimulus_changes_voltage(
    create_tmp_simulation_config_file, changes_voltage, tmp_path, run_neurodamus,
):
    """Active inputs affect soma voltage; intentional no-ops preserve the control trace."""
    run_neurodamus(create_tmp_simulation_config_file)
    stimulated = utils.ReportReader(tmp_path / "stimulated/voltage.h5")
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file)
    _assert_finite(stimulated)
    _assert_finite(control)
    assert stimulated.allclose(control) is not changes_voltage


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_stimulus_config({"module": "seclamp", "input_type": "voltage_clamp", "voltage": -50,
                       "series_resistance": 0.01, "delay": 0,
                       "voltage_levels": [-60, -40], "duration_levels": [5, 10]})],
    indirect=True,
)
def test_seclamp_voltage_levels(create_tmp_simulation_config_file, tmp_path, run_neurodamus):
    """The soma follows the clamp's last level (-40 mV, held from 15 ms) before the clamp ends."""
    run_neurodamus(create_tmp_simulation_config_file)
    report = utils.ReportReader(tmp_path / "stimulated/voltage.h5")
    _assert_finite(report)
    for _, data in report.populations.values():
        late = data.loc[(data.index >= 16) & (data.index < 20)]
        assert late.size
        np.testing.assert_allclose(late.to_numpy(), -40, atol=1)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [pytest.param(_stimulus_config(stimulus), id=name) for name, stimulus in [
        ("ou", {"module": "ornstein_uhlenbeck", "mean": 0.1, "sigma": 0.02, "tau": 2,
                "random_seed": 123}),
        ("shot-noise", {"module": "shot_noise", "rate": 1000, "amp_mean": -0.1,
                        "amp_var": 0.01, "rise_time": 0.2, "decay_time": 2,
                        "random_seed": 123}),
    ]],
    indirect=True,
)
def test_seeded_stimulus_independent_of_electrode_mode(
    create_tmp_simulation_config_file, tmp_path, run_neurodamus,
):
    """With a fixed seed, injecting through a physical electrode (MembraneCurrentSource)
    reproduces the IClamp trace exactly: same random stream, same effect on voltage."""
    run_neurodamus(create_tmp_simulation_config_file)
    iclamp = utils.ReportReader(tmp_path / "stimulated/voltage.h5")

    def use_electrode(config):
        config["inputs"]["stimulus"]["represents_physical_electrode"] = True

    electrode = _rerun(run_neurodamus, create_tmp_simulation_config_file, "electrode",
                       use_electrode)
    _assert_finite(iclamp)
    assert iclamp == electrode
    assert not iclamp.allclose(_run_control(run_neurodamus, create_tmp_simulation_config_file))


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_stimulus_config({
        "module": "spatially_uniform_e_field", "input_type": "extracellular_stimulation",
        "fields": [{"Ex": 50, "Ey": -25, "Ez": 75, "frequency": 100},
                   {"Ex": 100, "Ey": -50, "Ez": 50, "frequency": 0}],
        "ramp_up_time": 3, "ramp_down_time": 4,
    })],
    indirect=True,
)
def test_e_field_superposition(create_tmp_simulation_config_file, tmp_path, run_neurodamus):
    """Two fields in one input match the same fields given as two separate inputs."""
    run_neurodamus(create_tmp_simulation_config_file)
    combined = utils.ReportReader(tmp_path / "stimulated/voltage.h5")

    def split_fields(config):
        stimulus = config["inputs"]["stimulus"]
        first, second = stimulus["fields"]
        stimulus["fields"] = [first]
        config["inputs"]["second"] = {**stimulus, "fields": [second]}

    split = _rerun(run_neurodamus, create_tmp_simulation_config_file, "split", split_fields)
    _assert_finite(combined)
    assert combined.allclose(split, rtol=1e-6, atol=1e-6)
    assert not combined.allclose(_run_control(run_neurodamus, create_tmp_simulation_config_file))


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, message",
    [pytest.param({"simconfig_fixture": "v5_sonata_config", "extra_config": {
        "inputs": {"override_field": True, "invalid": {
            "input_type": "current_clamp", "node_set": "Mini5", "delay": 0,
            "duration": 5, **stimulus,
        }}, "reports": "delete_field",
    }}, message, id=name) for name, stimulus, message in [
        ("ou-tau", {"module": "ornstein_uhlenbeck", "mean": 0.1, "sigma": 0.1,
                    "tau": -1}, "relaxation time must be non-negative"),
        ("ou-sigma", {"module": "ornstein_uhlenbeck", "mean": 0.1, "sigma": 0,
                      "tau": 1}, "standard deviation must be positive"),
        ("relative-ou-sigma", {"module": "relative_ornstein_uhlenbeck", "mean_percent": 20,
                               "sd_percent": 0, "tau": 1}, "standard deviation must be positive"),
        ("shot-rise-time", {"module": "shot_noise", "rate": 100, "amp_mean": 0.1,
                            "amp_var": 0.1, "rise_time": 2, "decay_time": 1},
         "rise time must be smaller than decay time"),
        ("shot-amplitude", {"module": "shot_noise", "rate": 100, "amp_mean": 0,
                            "amp_var": 0.1, "rise_time": 0.1, "decay_time": 1},
         "amplitude mean must be non-zero"),
        ("shot-variance", {"module": "shot_noise", "rate": 100, "amp_mean": 0.1,
                           "amp_var": 0, "rise_time": 0.1, "decay_time": 1},
         "amplitude variance must be positive"),
        ("relative-shot-skew", {"module": "relative_shot_noise", "mean_percent": 20,
                                "sd_percent": 10, "relative_skew": 2,
                                "rise_time": 0.1, "decay_time": 1},
         "relative skewness must be in [0,1]"),
        ("absolute-shot-sigma", {"module": "absolute_shot_noise", "mean": 0.1, "sigma": 0,
                                 "rise_time": 0.1, "decay_time": 1}, "stdev must be positive"),
        ("relative-shot-sigma", {"module": "relative_shot_noise", "mean_percent": 20,
                                 "sd_percent": 0, "rise_time": 0.1, "decay_time": 1},
         "stdev percent must be positive"),
        ("pulse-overlap", {"module": "pulse", "amp_start": 0.1, "frequency": 100,
                           "width": 30}, "longer than the pulse interval"),
        ("sinusoidal-dt", {"module": "sinusoidal", "amp_start": 0.1, "frequency": 100,
                           "dt": 0}, "time-step must be positive"),
        ("ou-dt", {"module": "ornstein_uhlenbeck", "mean": 0.1, "sigma": 0.1,
                   "tau": 1, "dt": 0}, "time-step must be positive"),
        ("noise-variance", {"module": "noise", "mean": 0.1, "variance": 0},
         "variance must be positive"),
    ]], indirect=["create_tmp_simulation_config_file"],
)
def test_invalid_stimulus_config(create_tmp_simulation_config_file, message, run_neurodamus):
    result = run_neurodamus(create_tmp_simulation_config_file, check=False)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig",
      "extra_config": {
          "inputs": {
              "Stimulus": {
                  "module": "linear",
                  "input_type": "current_clamp",
                  "delay": 0,
                  "duration": 50,
                  "node_set": "RingA",
                  "amp_start": 10,
                  "amp_end": 10,
                  "represents_physical_electrode": True,
                  }
              },
          "reports": {
              "report": {
                  "type": "compartment",
                  "cells": "RingA",
                  "variable_name": "v",
                  "sections": "soma",
                  "dt": 0.1,
                  "start_time": 0,
                  "end_time": 50,
                  }
              }
          }
      }],
    indirect=True,
)
def test_current_replay_linear(create_tmp_simulation_config_file, tmp_path):
    # run using `inputs::Stimulus`
    subprocess.run(
        ["neurodamus", create_tmp_simulation_config_file, f"--output-path={tmp_path}/input"],
        check=True,
        capture_output=True,
    )

    # run it with current input
    path = tmp_path / "linear.h5"
    ssc = libsonata.SimulationConfig.from_file(create_tmp_simulation_config_file).input("Stimulus")
    ss = st.SignalSource().add_ramp(amp1=ssc.amp_start, amp2=ssc.amp_end, duration=ssc.duration)

    times = ss.time_vec.as_numpy().astype(np.float32)
    data = ss.stim_vec.as_numpy().astype(np.float32)
    utils.write_single_compartment_report(path,
                                          times,
                                          [data, data, data],
                                          population="RingA",
                                          node_ids=[0, 1, 2])

    with open(create_tmp_simulation_config_file, encoding="utf-8") as fd:
        sim_config_data = json.load(fd)

    sim_config_data["inputs"] = {
        "ex_input_replay": {
            "input_type": "current_clamp",
            "module": "replay",
            "delay": 0.0,
            "duration": 50.0,
            "path": str(path),
            "interpolate": False,
            "node_set": "RingA",
            }
        }

    with open(create_tmp_simulation_config_file, "w", encoding="utf-8") as fd:
        json.dump(sim_config_data, fd)

    subprocess.run(
        [
            "neurodamus",
            create_tmp_simulation_config_file,
            f"--output-path={tmp_path}/current-replay",
        ],
        check=True,
        capture_output=True,
    )

    stimulated_report = utils.ReportReader(tmp_path / "input/report.h5")
    replayed_report = utils.ReportReader(tmp_path / "current-replay/report.h5")
    assert stimulated_report == replayed_report
