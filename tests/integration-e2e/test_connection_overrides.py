"""Connection overrides exercised through the CLI and SONATA synapse reports."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurodamus import Neurodamus
from neurodamus.core import NeuronWrapper as Nd
from tests.conftest import RINGTEST_DIR, SIM_DIR
from tests import utils
from tests.utils import ReportReader


def _synapse_configure_config(*extra_overrides):
    return {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5},
        "connection_overrides": [{
            "name": "synapse_time_constant", "source": "RingA", "target": "RingA:oneCell",
            "synapse_configure": "%s.tau_d_GABAA = 7", "delay": 0,
        }, *extra_overrides],
        "reports": {"synapses": {
            "type": "synapse", "cells": "RingA:oneCell", "sections": "all",
            "variable_name": "ProbGABAAB_EMS.tau_d_GABAA", "dt": 0.1,
            "start_time": 3, "end_time": 5,
        }},
    }}


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        pytest.param(_synapse_configure_config(), id="immediate"),
        # Delayed blocks only change weights (ConnectionManager.configure_connections),
        # so their synapse_configure must not override the immediate one.
        pytest.param(_synapse_configure_config({
            "name": "delayed_weight", "source": "RingA", "target": "RingA:oneCell",
            "weight": 0, "delay": 2, "synapse_configure": "%s.tau_d_GABAA = 99",
        }), id="delayed-configure-ignored"),
    ],
    indirect=True,
)
def test_synapse_configure_report(create_tmp_simulation_config_file, tmp_path, run_neurodamus):
    run_neurodamus(create_tmp_simulation_config_file)
    report = ReportReader(tmp_path / "output/synapses.h5")
    assert report.populations
    for _, data in report.populations.values():
        assert data.size
        np.testing.assert_allclose(data.to_numpy(), 7)


def _pulse(node_set, amp=10, duration=30):
    """Repeated suprathreshold pulses so that the presynaptic cells spike several times."""
    return {"pulse": {
        "module": "pulse", "input_type": "current_clamp", "node_set": node_set,
        "delay": 1, "duration": duration, "amp_start": amp, "width": 1, "frequency": 100,
    }}


def _voltage_report(cells, tstop):
    return {"voltage": {
        "type": "compartment", "cells": cells, "sections": "soma", "variable_name": "v",
        "dt": 0.1, "start_time": 0, "end_time": tstop,
    }}


def _run_control(run_neurodamus, config_file, edit, output_dir="control"):
    """Rerun the config through the CLI after `edit`, returning its voltage report."""
    config_file = Path(config_file)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    edit(config)
    config.setdefault("output", {})["output_dir"] = output_dir
    config_file.write_text(json.dumps(config), encoding="utf-8")
    run_neurodamus(config_file)
    return ReportReader(config_file.parent / output_dir / "voltage.h5")


def _without_overrides(config):
    config.pop("connection_overrides")


def _voltage(tmp_path):
    report = ReportReader(tmp_path / "output/voltage.h5")
    assert report.populations
    for _, data in report.populations.values():
        assert data.size
        assert np.isfinite(data.to_numpy()).all()
    return report


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "network": str(RINGTEST_DIR / "circuit_config_neuromodulation.json"),
        "run": {"tstop": 20},
        "inputs": {**_pulse("RingA"), "neuromodulatory": {
            "module": "synapse_replay", "input_type": "spikes", "node_set": "RingB",
            "delay": 0, "duration": 20,
            "spike_file": str(RINGTEST_DIR / "neuromodulation/proj_spikes.h5"),
        }},
        "connection_overrides": [{
            "name": "neuromodulatory", "source": "virtual_neurons", "target": "RingB",
            "weight": 2, "neuromodulation_strength": 0.33, "neuromodulation_dtc": 77.7,
        }],
        "reports": _voltage_report("RingB", 20),
    }}], indirect=True,
)
def test_neuromodulation_override(create_tmp_simulation_config_file, tmp_path, run_neurodamus):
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
    overridden = _voltage(tmp_path)
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file, _without_overrides)
    # The synapse mechanisms in use (ProbAMPANMDA_EMS/ProbGABAAB_EMS from the OBI common
    # models) never read the neuromodulation strength and dtc stored on the NetCon, so the
    # override cannot change the output. If this starts failing, the mechanisms gained
    # neuromodulation support: assert that the reports differ instead.
    assert overridden == control


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, rate",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 20},
        "connection_overrides": [{
            "name": "minis", "source": "RingA", "target": "RingA:oneCell",
            "spont_minis": rate,
        }],
        "reports": _voltage_report("RingA:oneCell", 20),
    }}, rate, id=f"rate-{rate}") for rate in [0, 100]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_spontaneous_minis_override(create_tmp_simulation_config_file, rate, tmp_path,
                                    run_neurodamus):
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.get_edge_manager("RingA", "RingA")
    connection = next(manager.get_connections(1, 0))
    if rate:
        assert connection._spont_minis.rate == rate
    else:
        assert connection._spont_minis is None
    nd.run()
    overridden = _voltage(tmp_path)
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file, _without_overrides)
    # The cell gets no other input, so only minis can move its voltage.
    assert overridden.allclose(control) is not bool(rate)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, expected",
    # Depression only shows once vesicles must recover between spikes, hence the long run.
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 100},
        "inputs": _pulse("RingA_Cell0", duration=90),
        "connection_overrides": [{
            "name": "override", "source": "RingA", "target": "RingA:oneCell", **override,
        }],
        "reports": _voltage_report("RingA:oneCell", 100),
    }}, expected, id=name) for name, override, expected in [
        ("weight", {"weight": 2}, {"weight": 2}),
        ("synapse-delay", {"synapse_delay_override": 3}, {"delay": 3}),
        ("depression", {"synapse_configure": "%s.Dep = 4"}, {"depression_time": 4}),
    ]], indirect=["create_tmp_simulation_config_file"],
)
def test_connection_override_parameters(create_tmp_simulation_config_file, expected, tmp_path,
                                        run_neurodamus):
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
    overridden = _voltage(tmp_path)
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file, _without_overrides)
    assert not overridden.allclose(control)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, populations, source, target, mechanism",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 30},
        "inputs": _pulse("RingA"),
        "connection_overrides": [{
            "name": "inhibitory", "source": "RingA", "target": "RingB", "modoverride": "GABAAB",
        }],
        "reports": _voltage_report("RingB", 30),
    }}, ("RingA", "RingB"), 0, 1000, "ProbGABAAB_EMS", id="inhibitory"),
     pytest.param({"src_dir": str(SIM_DIR / "sscx-v7-plasticity"),
        "simconfig_file": "simulation_config_base.json", "extra_config": {
            "run": {"tstop": 30},
            "inputs": _pulse("pre_L5_PC", amp=3),
            "connection_overrides": [{
                "name": "plasticity", "source": "pre_L5_PC", "target": "post_L5_PC",
                "modoverride": "GluSynapse", "weight": 0.8,
            }],
            "reports": _voltage_report("post_L5_PC", 30),
        }}, ("All", "All"), 4, 0, "GluSynapse", id="plasticity")],
    indirect=["create_tmp_simulation_config_file"],
)
def test_synapse_mechanism_override(
    create_tmp_simulation_config_file, populations, source, target, mechanism, tmp_path,
    run_neurodamus,
):
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.get_edge_manager(*populations)
    connection = next(manager.get_connections(target, source))
    assert connection.synapses
    assert all(synapse.hname().startswith(mechanism + "[") for synapse in connection.synapses)
    if mechanism == "GluSynapse":
        assert all(nc.weight[0] == 1 for nc in connection._netcons)
    nd.run()
    overridden = _voltage(tmp_path)
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file, _without_overrides)
    assert not overridden.allclose(control)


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


def _zero_weight_config(*extra_overrides):
    return {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 20},
        "inputs": _pulse("RingA_Cell0"),
        "connection_overrides": [
            {"name": "off", "source": "RingA", "target": "RingB", "weight": 0},
            *extra_overrides,
        ],
        "reports": _voltage_report("RingB", 20),
    }}


def _only_disabling_override(config):
    config["connection_overrides"] = config["connection_overrides"][:1]


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, delayed",
    [
        pytest.param(_zero_weight_config(), False, id="disabled"),
        pytest.param(_zero_weight_config(*[
            {"name": f"at-{time}", "source": "RingA", "target": "RingB",
             "delay": time, "weight": time}
            for time in [4, 2]
        ]), True, id="delayed-reactivation"),
    ],
    indirect=["create_tmp_simulation_config_file"],
)
def test_zero_weight_pathway(create_tmp_simulation_config_file, delayed, tmp_path,
                             run_neurodamus):
    nd = Neurodamus(create_tmp_simulation_config_file)
    netcons = Nd.cvode.netconlist(nd._pc.gid2cell(0), nd._pc.gid2cell(1000), "")
    assert len(netcons) == int(delayed)
    if delayed:
        connection = next(nd.circuits.get_edge_manager("RingA", "RingB").get_connections(1000, 0))
        np.testing.assert_array_equal(connection._delay_vec.as_numpy(), [2, 4])
        np.testing.assert_array_equal(connection._delayweight_vec.as_numpy(), [2, 4])
        assert netcons[0].weight[0] == 0
    nd.run()
    overridden = _voltage(tmp_path)
    # Disabling must silence the pathway; reactivating must undo that.
    control = _run_control(run_neurodamus, create_tmp_simulation_config_file,
                           _only_disabling_override if delayed else _without_overrides)
    assert not overridden.allclose(control)
