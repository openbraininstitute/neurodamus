import json
from pathlib import Path

import libsonata
import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus import Neurodamus
from neurodamus.core.configuration import resolve_simulation_config
from neurodamus.core.simulation_runtime import SimulationRuntime
from neurodamus.io.sonata_config import load_simulation_config


def test_parse_base():
    sim_conf = libsonata.SimulationConfig.from_file(str(RINGTEST_DIR / "simulation_config.json"))
    raw_conf = load_simulation_config(sim_conf)
    assert sim_conf.run.random_seed == 1122
    assert raw_conf.run.base_seed == 1122


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "run": {
                "stimulus_seed": 42,
                "ionchannel_seed": 43,
                "minis_seed": 44,
                "synapse_seed": 45,
            },
            "conditions": {
                "extracellular_calcium": 1.2,
            }
        }
    },
], indirect=True)
def test_parse_run(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})
    # RNGSettings in hoc correctly initialized from Sonata
    runtime = SimulationRuntime(config)
    runtime.initialize()
    assert runtime.rng_info.getGlobalSeed() == 1122
    assert runtime.rng_info.getStimulusSeed() == 42
    assert runtime.rng_info.getIonChannelSeed() == 43
    assert runtime.rng_info.getMinisSeed() == 44
    assert runtime.rng_info.getSynapseSeed() == 45

    assert config.settings.run.population_name is None
    assert config.settings.run.nodeset_name == "Mosaic"
    assert config.settings.run.simulator == libsonata.SimulationConfig.SimulatorType.NEURON
    assert config.settings.run.tstop == 50.0
    assert config.settings.run.dt == 0.1
    assert config.settings.conditions.celsius == 35
    assert config.settings.conditions.v_init == -65
    assert config.settings.conditions.spike_location == libsonata.SimulationConfig.Conditions.SpikeLocation.soma
    assert config.settings.conditions.extracellular_calcium == 1.2

@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "conditions": {
                "extracellular_calcium": 1.2,
                "mechanisms": {
                    "GluSynapse": {
                        "cao_CR": 2.0,
                    }
                }
            }
        }
    },
], indirect=True)
def test_extracellular_calcium_warning(create_tmp_simulation_config, capsys):
    from neurodamus.node import Node

    Node(create_tmp_simulation_config, {"use_color": False})
    assert (
        "[WARNING] Value of cao_CR_GluSynapse (2.0) is not the same as extracellular_calcium (1.2)"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "conditions": {
                "spike_location": "AIS",
                "mechanisms": {
                    "ProbAMPANMDA_EMS": {
                        "init_depleted": False,
                        "minis_single_vesicle": True
                    }
                }
            }
        }
    },
], indirect=True)
def test_parse_conditions(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})

    cond = config.settings.conditions
    assert cond.randomize_gaba_rise_time == False
    assert cond.mechanisms["ProbAMPANMDA_EMS"]["init_depleted"] == False
    assert cond.mechanisms["ProbAMPANMDA_EMS"]["minis_single_vesicle"] == True
    assert config.settings.conditions.spike_location == libsonata.SimulationConfig.Conditions.SpikeLocation.AIS


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "run": {
                "random_seed": 12345,
                "stimulus_seed": 1122
            },
        }
    }
], indirect=True)
def test_parse_seeds(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})
    runtime = SimulationRuntime(config)
    runtime.initialize()
    assert runtime.rng_info.getGlobalSeed() == 12345
    assert runtime.rng_info.getStimulusSeed() == 1122
    assert runtime.rng_info.getIonChannelSeed() == 0
    assert runtime.rng_info.getMinisSeed() == 0
    assert runtime.rng_info.getSynapseSeed() == 0


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "conditions": {
                "modifications": [
                    {
                        "name": "no_SK_E2",
                        "node_set": "single",
                        "type": "configure_all_sections",
                        "section_configure": "%s.gSK_E2bar_SK_E2 = 0"
                    },
                    {
                        "name": "applyTTX",
                        "node_set": "single",
                        "type": "ttx"
                    }
                ]
            }
        }
    }
], indirect=True)
def test_parse_modifications(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})
    assert list(mod.name for mod in config.settings.modifications) == ["no_SK_E2", "applyTTX"]  # order preserved

    ttx_mod = config.settings.modifications[1]
    assert ttx_mod.type == libsonata.SimulationConfig.ModificationBase.ModificationType.ttx
    assert ttx_mod.node_set == "single"
    configure_all_sections_mod = config.settings.modifications[0]
    assert configure_all_sections_mod.type == (
        libsonata.SimulationConfig.ModificationBase.ModificationType.configure_all_sections
    )
    assert configure_all_sections_mod.node_set == "single"
    assert configure_all_sections_mod.section_configure == "%s.gSK_E2bar_SK_E2 = 0"


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "connection_overrides": [
                {
                    "name": "GABAB_erev",
                    "source": "Inhibitory",
                    "target": "Mosaic",
                    "weight": 1.0,
                    "synapse_delay_override": 0.5,
                    "synapse_configure": "%s.e_GABAA = -82.0 tau_d_GABAB_ProbGABAAB_EMS = 77",
                    "neuromodulation_dtc": 100,
                    "neuromodulation_strength": 0.75
                }
            ],
        }
    }
], indirect=True)
def test_parse_connections(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})
    conn = config.settings.connections[0]

    assert conn.name == "GABAB_erev"
    assert conn.source == "Inhibitory"
    assert conn.destination == "Mosaic"
    assert conn.weight == 1.0
    assert conn.delay == 0
    assert conn.synapse_delay_override == 0.5
    assert conn.synapse_configure == "%s.e_GABAA = -82.0 tau_d_GABAB_ProbGABAAB_EMS = 77"
    assert conn.neuromodulation_dtc == 100
    assert conn.neuromodulation_strength == 0.75
    assert conn.spont_minis is None
    assert conn.modoverride is None

@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "output": {
                "output_dir": ".",
                "spikes_file": "spikes.h5",
                "spikes_sort_order": "by_time"
            },
        }
    }
], indirect=True)
def test_parse_ouput(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})
    assert config.settings.run.spikes_file == f"{create_tmp_simulation_config.base_path}/spikes.h5"
    assert config.settings.run.spikes_sort_order == libsonata.SimulationConfig.Output.SpikesSortOrder.by_time


@pytest.mark.parametrize("create_tmp_simulation_config", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "inputs": {
                "hypamp_mosaic": {
                    "node_set": "200_L5_PCs",
                    "input_type": "current_clamp",
                    "module": "hyperpolarizing",
                    "delay": 0.0,
                    "duration": 10000.0
                },
                "RelativeShotNoise_L5E_inject": {
                    "node_set": "200_L5_PCs",
                    "input_type": "current_clamp",
                    "module": "relative_shot_noise",
                    "delay": 0.0,
                    "duration": 1000.0,
                    "decay_time": 4.0,
                    "rise_time": 0.4,
                    "relative_skew": 0.63,
                    "mean_percent": 70.0,
                    "sd_percent": 40.0
                },
                "subthreshould_mosaic": {
                    "module": "subthreshold",
                    "input_type": "current_clamp",
                    "delay": 0.0,
                    "duration": 30000.0,
                    "node_set": "Mosaic",
                    "percent_less": 50.0
                }
            }
        }
    }
], indirect=True)
def test_parse_inputs(create_tmp_simulation_config):
    config = resolve_simulation_config(create_tmp_simulation_config, {})

    inputs = config.settings.stimuli
    assert list(inputs) == ["hypamp_mosaic", "RelativeShotNoise_L5E_inject", "subthreshould_mosaic"]
    hp, shot, subthreshold = inputs.values()
    types = libsonata.SimulationConfig
    assert isinstance(hp, types.Hyperpolarizing)
    assert hp.module == types.InputBase.Module.hyperpolarizing
    assert hp.input_type == types.InputBase.InputType.current_clamp
    assert hp.node_set == "200_L5_PCs"
    assert hp.delay == 0
    assert hp.duration == 10000
    assert isinstance(shot, types.RelativeShotNoise)
    assert shot.module == types.InputBase.Module.relative_shot_noise
    assert shot.input_type == types.InputBase.InputType.current_clamp
    assert shot.decay_time == 4
    assert shot.rise_time == 0.4
    assert shot.delay == 0
    assert shot.duration == 1000
    assert shot.mean_percent == 70
    assert shot.relative_skew == 0.63
    assert shot.sd_percent == 40
    assert shot.dt == 0.25
    assert shot.random_seed is None
    assert subthreshold.module == types.InputBase.Module.subthreshold
    assert subthreshold.percent_less == 50
    with pytest.raises(TypeError):
        inputs["new"] = hp
    with pytest.raises(AttributeError):
        shot.dt = 1.0


def test_sonata_config_from_simulation_config_object():
    """load_simulation_config accepts a libsonata.SimulationConfig instance."""

    config_dict = {
        "network": str(RINGTEST_DIR / "circuit_config.json"),
        "node_sets_file": str(RINGTEST_DIR / "nodesets.json"),
        "run": {"random_seed": 1, "dt": 0.025, "tstop": 10},
    }

    sim_conf = libsonata.SimulationConfig(json.dumps(config_dict), str(RINGTEST_DIR))
    raw_conf = load_simulation_config(sim_conf)

    assert raw_conf.run.base_seed == 1
    assert raw_conf.run.dt == 0.025
    assert raw_conf.run.tstop == 10


def test_neurodamus_accepts_simulation_config_object():
    """Neurodamus can be initialised with a libsonata.SimulationConfig object."""

    config_dict = {
        "network": str(RINGTEST_DIR / "circuit_config.json"),
        "node_sets_file": str(RINGTEST_DIR / "nodesets.json"),
        "node_set": "Mosaic",
        "target_simulator": "NEURON",
        "run": {"random_seed": 1122, "dt": 0.1, "tstop": 50},
        "conditions": {"celsius": 35, "v_init": -65},
    }

    sim_conf = libsonata.SimulationConfig(json.dumps(config_dict), str(RINGTEST_DIR))
    nd = Neurodamus(sim_conf, disable_reports=True)

    assert len(nd.circuits.node_managers) > 0


def test_parsed_reports_are_sorted():
    """Every rank has to see the reports in the same order, whatever its Python hash seed."""
    names = ["soma", "lfp_b", "compartment", "lfp_a", "summation", "abc"]
    report = {"type": "compartment", "variable_name": "v", "dt": 0.1, "start_time": 0,
              "end_time": 1}
    contents = {
        "network": str(RINGTEST_DIR / "circuit_config.json"),
        "run": {"tstop": 1, "dt": 0.1, "random_seed": 1},
        "reports": {name: report for name in names},
    }
    raw_conf = load_simulation_config(libsonata.SimulationConfig(json.dumps(contents), str(RINGTEST_DIR)))
    assert list(raw_conf.reports) == sorted(names)
