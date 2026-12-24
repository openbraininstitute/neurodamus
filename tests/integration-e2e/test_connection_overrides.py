"""Connection overrides exercised through the CLI and SONATA synapse reports."""

import numpy as np
import pytest

from neurodamus import Neurodamus
from neurodamus.core import NeuronWrapper as Nd
from tests.conftest import RINGTEST_DIR, SIM_DIR
from tests import utils
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [pytest.param(
        {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
            "run": {"tstop": 5},
            "connection_overrides": [{
                "name": "synapse_time_constant", "source": "RingA", "target": "RingA:oneCell",
                "synapse_configure": "%s.tau_d_GABAA = 7", "delay": 0,
            }, *([{
                "name": "delayed_weight", "source": "RingA", "target": "RingA:oneCell",
                "weight": 0, "delay": delay, "synapse_configure": "%s.tau_d_GABAA = 99",
            }] if delay else [])],
            "reports": {"synapses": {
                "type": "synapse", "cells": "RingA:oneCell", "sections": "all",
                "variable_name": "ProbGABAAB_EMS.tau_d_GABAA", "dt": 0.1,
                "start_time": 3, "end_time": 5,
            }},
        }}, id=f"delay-{delay}",
    ) for delay in [0, 2]],
    indirect=True,
)
def test_synapse_configure_report(create_tmp_simulation_config_file, tmp_path, run_neurodamus):
    run_neurodamus(create_tmp_simulation_config_file)
    report = ReportReader(tmp_path / "output/synapses.h5")
    assert report.populations
    for _, data in report.populations.values():
        assert data.size
        np.testing.assert_allclose(data.to_numpy(), 7)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "network": str(RINGTEST_DIR / "circuit_config_neuromodulation.json"),
        "run": {"tstop": 20},
        "inputs": {"neuromodulatory": {
            "module": "synapse_replay", "input_type": "spikes", "node_set": "RingB",
            "delay": 0, "duration": 20,
            "spike_file": str(RINGTEST_DIR / "neuromodulation/proj_spikes.h5"),
        }},
        "connection_overrides": [{
            "name": "neuromodulatory", "source": "virtual_neurons", "target": "RingB",
            "weight": 2, "neuromodulation_strength": 0.33, "neuromodulation_dtc": 77.7,
        }],
    }}], indirect=True,
)
def test_neuromodulation_override(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file)
    cell = nd._pc.gid2cell(1000)
    connections = Nd.cvode.netconlist("", cell, "")
    assert cell.synlist.count() == 2  # Neuromodulation reuses a chemical synapse.
    assert len(connections) == 3
    replay = connections[2]
    assert replay.syn() == connections[1].syn()
    assert replay.weight[0] == 1
    assert replay.weight[1] == pytest.approx(0.33)
    assert replay.weight[2] == pytest.approx(77.7)
    nd.run()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, rate",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 20},
        "connection_overrides": [{
            "name": "minis", "source": "RingA", "target": "RingA:oneCell",
            "spont_minis": rate,
        }],
    }}, rate, id=f"rate-{rate}") for rate in [0, 100]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_spontaneous_minis_override(create_tmp_simulation_config_file, rate):
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.get_edge_manager("RingA", "RingA")
    connection = next(manager.get_connections(1, 0))
    if rate:
        assert connection._spont_minis.rate == rate
    else:
        assert connection._spont_minis is None
    nd.run()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, expected",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5},
        "connection_overrides": [{
            "name": "override", "source": "RingA", "target": "RingA:oneCell", **override,
        }],
    }}, expected, id=name) for name, override, expected in [
        ("weight", {"weight": 2}, {"weight": 2}),
        ("synapse-delay", {"synapse_delay_override": 3}, {"delay": 3}),
        ("depression", {"synapse_configure": "%s.Dep = 4"}, {"depression_time": 4}),
    ]], indirect=["create_tmp_simulation_config_file"],
)
def test_connection_override_parameters(create_tmp_simulation_config_file, expected):
    nd = Neurodamus(create_tmp_simulation_config_file)
    source, target, edges, selection = utils.get_edge_data(nd, "RingA", 0, "RingA", 1)
    connections = Nd.cvode.netconlist(nd._pc.gid2cell(source), nd._pc.gid2cell(target), "")
    assert len(connections)
    for index, connection in enumerate(connections):
        utils.check_netcon(nd.config, source, index, connection, edges, selection,
                           **{k: v for k, v in expected.items() if k != "depression_time"})
        utils.check_synapse(connection.syn(), edges, selection,
                            **{k: v for k, v in expected.items() if k == "depression_time"})
    nd.run()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, populations, source, target, mechanism",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5}, "connection_overrides": [{
            "name": "inhibitory", "source": "RingA", "target": "RingB", "modoverride": "GABAAB",
        }],
    }}, ("RingA", "RingB"), 0, 1000, "ProbGABAAB_EMS", id="inhibitory"),
     pytest.param({"src_dir": str(SIM_DIR / "sscx-v7-plasticity"),
        "simconfig_file": "simulation_config_base.json", "extra_config": {
            "run": {"tstop": 5}, "connection_overrides": [{
                "name": "plasticity", "source": "pre_L5_PC", "target": "post_L5_PC",
                "modoverride": "GluSynapse", "weight": 0.8,
            }],
        }}, ("All", "All"), 4, 0, "GluSynapse", id="plasticity")],
    indirect=["create_tmp_simulation_config_file"],
)
def test_synapse_mechanism_override(
    create_tmp_simulation_config_file, populations, source, target, mechanism,
):
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.get_edge_manager(*populations)
    connection = next(manager.get_connections(target, source))
    assert connection.synapses
    assert all(synapse.hname().startswith(mechanism + "[") for synapse in connection.synapses)
    if mechanism == "GluSynapse":
        assert all(nc.weight[0] == 1 for nc in connection._netcons)
    nd.run()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "connection_overrides": [{"name": "missing_plasticity_data", "source": "RingA",
                                  "target": "RingB", "modoverride": "GluSynapse"}],
    }}], indirect=True,
)
def test_missing_plasticity_parameters(create_tmp_simulation_config_file):
    with pytest.raises(AttributeError, match="Missing attribute Use_d_TM"):
        Neurodamus(create_tmp_simulation_config_file)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, delayed",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5},
        "connection_overrides": [{"name": "off", "source": "RingA", "target": "RingB", "weight": 0},
            *([{"name": f"at-{time}", "source": "RingA", "target": "RingB",
                "delay": time, "weight": weight} for time, weight in [(4, 4), (2, 2)]]
              if delayed else [])],
    }}, delayed, id="delayed-reactivation" if delayed else "disabled") for delayed in [False, True]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_zero_weight_pathway(create_tmp_simulation_config_file, delayed):
    nd = Neurodamus(create_tmp_simulation_config_file)
    netcons = Nd.cvode.netconlist(nd._pc.gid2cell(0), nd._pc.gid2cell(1000), "")
    assert len(netcons) == int(delayed)
    if delayed:
        connection = next(nd.circuits.get_edge_manager("RingA", "RingB").get_connections(1000, 0))
        np.testing.assert_array_equal(connection._delay_vec.as_numpy(), [2, 4])
        np.testing.assert_array_equal(connection._delayweight_vec.as_numpy(), [2, 4])
        assert netcons[0].weight[0] == 0
    nd.run()
