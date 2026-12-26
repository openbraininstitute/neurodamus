import json
import logging
from pathlib import Path

import pytest
import libsonata

from tests import utils
from tests.conftest import RINGTEST_DIR

from neurodamus.core.configuration import SimConfig
from neurodamus.io.sonata_config import SonataConfig
from neurodamus.utils.logging import setup_logging
from neurodamus import Neurodamus


def test_parse_base():
    sim_conf = libsonata.SimulationConfig.from_file(str(RINGTEST_DIR / "simulation_config.json"))
    raw_conf = SonataConfig(sim_conf)
    assert raw_conf._sim_conf.run.random_seed == 1122
    assert raw_conf.parsedRun.base_seed == 1122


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
    SimConfig.init(create_tmp_simulation_config, {})
    SimConfig.initialize_runtime()
    # RNGSettings in hoc correctly initialized from Sonata
    assert SimConfig.runtime.rng_info.getGlobalSeed() == 1122
    assert SimConfig.runtime.rng_info.getStimulusSeed() == 42
    assert SimConfig.runtime.rng_info.getIonChannelSeed() == 43
    assert SimConfig.runtime.rng_info.getMinisSeed() == 44
    assert SimConfig.runtime.rng_info.getSynapseSeed() == 45

    assert SimConfig.settings.run.population_name is None
    assert SimConfig.settings.run.nodeset_name == "Mosaic"
    assert SimConfig.settings.run.simulator == libsonata.SimulationConfig.SimulatorType.NEURON
    assert SimConfig.settings.run.tstop == 50.0
    assert SimConfig.settings.run.dt == 0.1
    assert SimConfig.settings.conditions.celsius == 35
    assert SimConfig.settings.conditions.v_init == -65
    assert SimConfig.settings.conditions.spike_location == libsonata.SimulationConfig.Conditions.SpikeLocation.soma
    assert SimConfig.settings.conditions.extracellular_calcium == 1.2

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
def test_extracellular_calcium_warning(create_tmp_simulation_config, caplog):
    setup_logging.logging_initted = True
    with caplog.at_level(logging.WARNING):
        SimConfig.init(create_tmp_simulation_config, {})
        SimConfig.initialize_runtime()
        assert ("Value of cao_CR_GluSynapse (2.0) is not the same as extracellular_calcium (1.2)"
                in caplog.text)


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
    SimConfig.init(create_tmp_simulation_config, {})

    cond = SimConfig.settings.conditions
    assert cond.randomize_gaba_rise_time == False
    assert cond.mechanisms["ProbAMPANMDA_EMS"]["init_depleted"] == False
    assert cond.mechanisms["ProbAMPANMDA_EMS"]["minis_single_vesicle"] == True
    assert SimConfig.settings.conditions.spike_location == libsonata.SimulationConfig.Conditions.SpikeLocation.AIS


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
    SimConfig.init(create_tmp_simulation_config, {})
    SimConfig.initialize_runtime()
    assert SimConfig.runtime.rng_info.getGlobalSeed() == 12345
    assert SimConfig.runtime.rng_info.getStimulusSeed() == 1122
    assert SimConfig.runtime.rng_info.getIonChannelSeed() == 0
    assert SimConfig.runtime.rng_info.getMinisSeed() == 0
    assert SimConfig.runtime.rng_info.getSynapseSeed() == 0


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
    SimConfig.init(create_tmp_simulation_config, {})
    assert list(mod.name for mod in SimConfig.settings.modifications) == ["no_SK_E2", "applyTTX"]  # order preserved

    ttx_mod = SimConfig.settings.modifications[1]
    assert ttx_mod.type == libsonata.SimulationConfig.ModificationBase.ModificationType.ttx
    assert ttx_mod.node_set == "single"
    configure_all_sections_mod = SimConfig.settings.modifications[0]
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
    SimConfig.init(create_tmp_simulation_config, {})
    conn = SimConfig.settings.connections[0]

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
    SimConfig.init(create_tmp_simulation_config, {})
    assert SimConfig.settings.run.spikes_file == f"{create_tmp_simulation_config.base_path}/spikes.h5"
    assert SimConfig.settings.run.spikes_sort_order == libsonata.SimulationConfig.Output.SpikesSortOrder.by_time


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
    SimConfig.init(create_tmp_simulation_config, {})

    inputs = SimConfig.settings.stimuli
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


def test_sonata_config_from_simulation_config_object():
    """SonataConfig accepts a libsonata.SimulationConfig instance."""

    config_dict = {
        "network": str(RINGTEST_DIR / "circuit_config.json"),
        "node_sets_file": str(RINGTEST_DIR / "nodesets.json"),
        "run": {"random_seed": 1, "dt": 0.025, "tstop": 10},
    }

    sim_conf = libsonata.SimulationConfig(json.dumps(config_dict), str(RINGTEST_DIR))
    raw_conf = SonataConfig(sim_conf)

    assert raw_conf.parsedRun.base_seed == 1
    assert raw_conf.parsedRun.dt == 0.025
    assert raw_conf.parsedRun.tstop == 10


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
    raw_conf = SonataConfig(libsonata.SimulationConfig(json.dumps(contents), str(RINGTEST_DIR)))
    assert list(raw_conf.parsedReports) == sorted(names)
