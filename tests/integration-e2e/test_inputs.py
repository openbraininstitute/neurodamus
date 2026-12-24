import json
import subprocess

import libsonata
import numpy as np
import pytest

from tests import utils
from tests.conftest import SIM_DIR

import neurodamus.core.stimuli as st


_STIMULI = [
    {"module": "linear", "amp_start": 0.1, "amp_end": 0.4},
    {"module": "relative_linear", "percent_start": 20, "percent_end": 80},
    {"module": "hyperpolarizing"},
    {"module": "ornstein_uhlenbeck", "tau": 0, "sigma": 0.02, "mean": 0.1},
    {"module": "ornstein_uhlenbeck", "tau": 2, "sigma": 0.01, "mean": -0.1},
    {"module": "relative_ornstein_uhlenbeck", "tau": 2, "sd_percent": 10, "mean_percent": -100},
    {"module": "subthreshold", "percent_less": 20},
    {"module": "sinusoidal", "amp_start": 0.3, "frequency": 100, "dt": 0.1},
    {"module": "noise", "mean": 0.1, "variance": 0.01},
    {"module": "noise", "mean_percent": 20, "variance": 10},
    {"module": "ornstein_uhlenbeck", "mean": 0.1, "sigma": 0.02, "tau": 2,
     "random_seed": 123},
    {"module": "shot_noise", "rate": 1000, "amp_mean": -0.1, "amp_var": 0.01,
     "rise_time": 0.2, "decay_time": 2, "random_seed": 123},
    *[
        {"module": module, "input_type": mode, **parameters}
        for mode in ["current_clamp", "conductance"]
        for module, parameters in [
            ("ornstein_uhlenbeck", {"mean": 0.1, "sigma": 0.02, "tau": 2}),
            ("relative_ornstein_uhlenbeck", {"mean_percent": 20, "sd_percent": 10,
                                          "tau": 2}),
            ("shot_noise", {"rate": 1000, "amp_mean": 0.1, "amp_var": 0.01,
                            "rise_time": 0.2, "decay_time": 2}),
            ("absolute_shot_noise", {"mean": 0.1, "sigma": 0.05,
                                     "rise_time": 0.2, "decay_time": 2}),
            ("relative_shot_noise", {"mean_percent": 20, "sd_percent": 10,
                                     "rise_time": 0.2, "decay_time": 2}),
        ]
    ],
    {"module": "spatially_uniform_e_field", "input_type": "extracellular_stimulation",
     "fields": [{"Ex": 50, "Ey": -25, "Ez": 75, "frequency": 100},
                {"Ex": 100, "Ey": -50, "Ez": 50, "frequency": 0}],
     "ramp_up_time": 3, "ramp_down_time": 4},
    {"module": "seclamp", "input_type": "voltage_clamp", "voltage": -50,
     "series_resistance": 0.01, "delay": 0},
    {"module": "seclamp", "input_type": "voltage_clamp", "voltage": -50,
     "series_resistance": 0.01, "delay": 0, "voltage_levels": [-60, -40],
     "duration_levels": [5, 10]},
]


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, changes_voltage",
    [pytest.param(
        {"simconfig_fixture": "v5_sonata_config", "extra_config": {
            "target_simulator": "NEURON",
            "node_set": target,
            **({"network": str(SIM_DIR / "sscx-v7-plasticity/sub_L5_5cells/circuit_config.json")}
               if target == "L5_5cells" else {}),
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
        }}, changes_voltage,
        id=f"{stimulus['module']}-{stimulus.get('input_type', 'current_clamp')}"
           f"-{'relative' if 'mean_percent' in stimulus else 'absolute'}"
           f"-{'seeded' if 'random_seed' in stimulus else 'default'}"
           f"-{'active' if changes_voltage else 'noop'}",
    ) for stimulus, changes_voltage in [
        *[(stimulus, True) for stimulus in _STIMULI],
        *[(stimulus, False) for stimulus in [
            {"module": "linear", "amp_start": 0, "amp_end": 0},
            {"module": "shot_noise", "rate": 100, "amp_mean": 0.1, "amp_var": 0.01,
             "rise_time": 0.2, "decay_time": 2, "duration": 0},
            {"module": "relative_linear", "percent_start": 0, "percent_end": 0},
            {"module": "pulse", "amp_start": 0.1, "frequency": 0, "width": 1},
            {"module": "sinusoidal", "amp_start": 0.1, "frequency": 0},
            {"module": "shot_noise", "rate": 0, "amp_mean": 0.1, "amp_var": 0.01,
             "rise_time": 0.2, "decay_time": 2},
            {"module": "relative_shot_noise", "mean_percent": 0, "sd_percent": 10,
             "rise_time": 0.2, "decay_time": 2},
        ]],
    ]
     for target in ["L5_5cells" if stimulus.get("input_type") == "conductance"
                    and stimulus["module"].startswith("relative_") else "Mini5"]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_configured_stimulus_changes_voltage(
    create_tmp_simulation_config_file, changes_voltage, tmp_path, run_neurodamus,
):
    """Active inputs affect soma voltage; intentional no-ops preserve the control trace."""
    config_file = create_tmp_simulation_config_file
    run_neurodamus(config_file)
    stimulated = utils.ReportReader(tmp_path / "stimulated/voltage.h5")

    with open(config_file, encoding="utf-8") as fd:
        config = json.load(fd)
    stimulus = config["inputs"]["stimulus"]
    if "voltage_levels" in stimulus:
        for _, data in stimulated.populations.values():
            late = data.loc[(data.index >= 16) & (data.index < 20)]
            assert late.size
            np.testing.assert_allclose(late.to_numpy(), stimulus["voltage_levels"][-1], atol=1)
    if "random_seed" in stimulus or "fields" in stimulus:
        if "fields" in stimulus:
            first, second = stimulus["fields"]
            stimulus["fields"] = [first]
            config["inputs"]["second"] = {**stimulus, "fields": [second]}
        else:
            stimulus["represents_physical_electrode"] = True
        config["output"]["output_dir"] = "repeated"
        with open(config_file, "w", encoding="utf-8") as fd:
            json.dump(config, fd)
        run_neurodamus(config_file)
        repeated = utils.ReportReader(tmp_path / "repeated/voltage.h5")
        tolerance = {"rtol": 1e-6, "atol": 1e-6} if "fields" in stimulus else {}
        assert stimulated.allclose(repeated, **tolerance)
    config.pop("inputs")
    config["output"]["output_dir"] = "control"
    with open(config_file, "w", encoding="utf-8") as fd:
        json.dump(config, fd)
    run_neurodamus(config_file)
    control = utils.ReportReader(tmp_path / "control/voltage.h5")
    for report in [stimulated, control]:
        assert report.populations
        for _, data in report.populations.values():
            assert data.size and np.isfinite(data.to_numpy()).all()
    assert stimulated.allclose(control) is not changes_voltage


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
