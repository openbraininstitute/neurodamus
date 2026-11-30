"""Test all configurable parameters of `connection_overrides` in `simulation_config.json`.

Reference:
https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html#connection-overrides
"""

import json
import logging
import shutil

import h5py
import libsonata
import numpy as np
import pytest
from scipy.signal import find_peaks

from tests import utils
from tests.conftest import RINGTEST_DIR

from neurodamus.core.configuration import SimConfig
from neurodamus.io.synapse_reader import SonataReader
from neurodamus import Neurodamus
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.connection import NetConType


def _unset_weight_is_none():
    config = {
        "run": {"tstop": 1, "dt": 0.1, "random_seed": 1},
        "connection_overrides": [{"name": "x", "source": "a", "target": "b"}],
    }
    overrides = libsonata.SimulationConfig(json.dumps(config), "/").connection_overrides()
    return overrides[0].weight is None


needs_unset_weight = pytest.mark.skipif(
    not _unset_weight_is_none(), reason="libsonata gives an unset override weight the value 1"
)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2A",
                    "source": "RingA",
                    "target": "RingA",
                    "weight": 1001.1,
                    "synapse_configure": "%s.Fac = 1002.1 %s.Dep = 1003.1",
                    "delay": 0.0,
                    "synapse_delay_override": 1004.1
                },
                {
                    "name": "A2A_delayed",
                    "source": "RingA",
                    "target": "RingA",
                    "weight": 1005.1,
                    "synapse_configure": "%s.Fac = 1005.1",
                    "delay": 1.0
                },
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "synapse_configure": "%s.NMDA_ratio = 1006.1",
                },
            ]
        },
    },
], indirect=True)
def test_synapse_change_simple_parameters(create_tmp_simulation_config_file):
    """Tests simple synapse parameter changes."""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    connections = [
        ("RingA", 2, "RingA", 0),
        ("RingB", 1, "RingB", 0),
        ("RingA", 0, "RingB", 0),
    ]

    overrides = {
        ("RingA", "RingA"): {
            "weight": 1001.1,
            "depression_time": 1003.1,
            "facilitation_time": 1002.1,
            "delay": 1004.1
        },
        ("RingA", "RingB"): {
            "hname": "ProbAMPANMDA_EMS",
            "NMDA_ratio": 1006.1
        }}
    for src_pop, src_raw_gid, tgt_pop, tgt_raw_gid in connections:
        src_gid, tgt_gid, edges, selection = utils.get_edge_data(
            nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
        src_cell, tgt_cell = nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid)

        nclist = Nd.cvode.netconlist(src_cell, tgt_cell, "")
        assert len(nclist)
        kwargs = overrides.get((src_pop, tgt_pop), {})
        for nc_id, nc in enumerate(nclist):
            if kwargs:
                # Check that we are not testing when `conductance` is 1.0.
                # Why? Because `weight` is a multiplier of `conductance`:
                # replacement and multiplication have the same effect
                # when `conductance` is 1.0. The behavior cannot be fully
                # tested in that case.
                assert not np.isclose(edges.get_attribute("conductance", selection)[nc_id], 1.0)
            utils.check_netcon(src_gid, nc_id, nc, edges, selection, **kwargs)
            utils.check_synapse(nc.syn(), edges, selection, **kwargs)

    nd.solve(3.0)

    overrides["RingA", "RingA"]["weight"] = 1005.1
    for src_pop, src_raw_gid, tgt_pop, tgt_raw_gid in connections:
        src_gid, tgt_gid, edges, selection = utils.get_edge_data(
            nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
        src_cell, tgt_cell = nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid)
        nclist = Nd.cvode.netconlist(src_cell, tgt_cell, "")
        assert len(nclist)
        kwargs = overrides.get((src_pop, tgt_pop), {})
        for nc_id, nc in enumerate(nclist):
            # voltage changed from v_init, everything else (i.e. facilitation_time)
            # should be ignored
            utils.check_netcon(src_gid, nc_id, nc, edges, selection,
                               v_init=src_cell.soma[0](0.5).v, **kwargs)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "weight": 0,
                }
            ]
        },
    },
], indirect=True)
def test_synapse_without_weight(create_tmp_simulation_config_file):
    """Test that 0 weight removes the netcon"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    connections = [
        ("RingA", 2, "RingA", 0),
        ("RingB", 1, "RingB", 0),
        ("RingA", 0, "RingB", 0),
    ]

    for src_pop, src_raw_gid, tgt_pop, tgt_raw_gid in connections:
        src_gid, tgt_gid, _edges, _selection = utils.get_edge_data(
            nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
        src_cell, tgt_cell = nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid)

        nclist = Nd.cvode.netconlist(src_cell, tgt_cell, "")
        assert len(nclist) == (0 if src_pop == "RingA" and tgt_pop == "RingB" else 1)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "modoverride": "GABAAB",
                }
            ]
        },
    },
], indirect=True)
def test_synapse_modoverride(create_tmp_simulation_config_file):
    """Test modoverride"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    connections = [
        ("RingA", 2, "RingA", 0),
        ("RingB", 1, "RingB", 0),
        ("RingA", 0, "RingB", 0),
    ]

    overrides = {("RingA", "RingB"): {
        "hname": "ProbGABAAB_EMS",
    }}
    for src_pop, src_raw_gid, tgt_pop, tgt_raw_gid in connections:
        src_gid, tgt_gid, edges, selection = utils.get_edge_data(
            nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
        src_cell, tgt_cell = nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid)

        nclist = Nd.cvode.netconlist(src_cell, tgt_cell, "")
        assert len(nclist)
        kwargs = overrides.get((src_pop, tgt_pop), {})
        for nc_id, nc in enumerate(nclist):
            utils.check_netcon(src_gid, nc_id, nc, edges, selection, **kwargs)
            utils.check_synapse(nc.syn(), edges, selection, **kwargs)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "modoverride": "GluSynapse",
                }
            ]
        },
    },
], indirect=True)
def test_gluSynapse_modoverride(create_tmp_simulation_config_file):
    """Test modoverride with gluSynapse.

    It raises an error because of missing data in the edge file
    """
    with pytest.raises(AttributeError, match="Missing attribute Use_d_TM in the SONATA edge file"):
        Neurodamus(create_tmp_simulation_config_file, disable_reports=True)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "spont_minis": 200
                }
            ]
        }
    },
], indirect=True)
def test_spont_minis_simple(create_tmp_simulation_config_file):
    """Test spont_minis standard behavior.

    This test verifies that a spont_minis is correctly added to
    the simulation, preserving essential properties from existing
    netcons while enforcing expected modifications.

    The test is divided in 2 parts:
    - check that the spont_minis is added, neuron sees it
    and the other netcons are unaffected
    - run a simulation and see spikes at roughly the correct
    firing rate
    """
    nd = Neurodamus(create_tmp_simulation_config_file)
    # get all the netcons targetting 1000 from neuron directly
    cell = nd._pc.gid2cell(1000)
    nclist = Nd.cvode.netconlist("", cell, "")
    assert len(nclist) == 3
    # assert that the old netcons are still there
    assert nclist[0].srcgid() == 0
    assert nclist[1].srcgid() == 1001
    # test the spont_minis netcon
    assert nclist[2].srcgid() == -1
    assert nclist[2].weight[4] == int(NetConType.NC_SPONTMINI)
    # weight is set as the weight of the original netcon
    assert nclist[2].weight[0] == nclist[0].weight[0]
    # delay is always set to 0.1. Check connection.SpontMinis.create_on
    assert nclist[2].delay == pytest.approx(0.1)

    voltage_trace = Nd.Vector()
    cell_ringB = nd.circuits.get_node_manager("RingB").get_cell(1000)
    voltage_trace.record(cell_ringB._cellref.soma[0](0.5)._ref_v)
    Nd.finitialize()  # reinit for the recordings to be registered
    nd.run()

    peaks_pos = find_peaks(voltage_trace, prominence=0.3)[0]
    np.testing.assert_allclose(peaks_pos, [15, 58, 125, 167, 272, 306, 388])

    # debug: print the voltage_trage and the detected peaks
    # import matplotlib.pyplot as plt
    # trace = np.array(voltage_trace)
    # plt.figure()
    # plt.plot(trace, label="Voltage trace")
    # plt.scatter(peaks_pos, trace[peaks_pos], marker="x", s=80, label="Peaks")
    # plt.grid(True)
    # plt.xlabel("Time index")
    # plt.ylabel("Voltage (mV)")
    # plt.title("Spontaneous Minis Trace with Peaks")
    # plt.legend()
    # plt.show()


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "conditions": {
                "mechanisms": {
                    "ProbAMPANMDA_EMS": {
                        "tau_d_NMDA": 1001.1
                    },
                },
            },
        },
    },
], indirect=True)
def test_override_globals_from_conditions(create_tmp_simulation_config_file):
    """Override global synapse variable from the conditions section."""
    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    assert np.isclose(Nd.h.tau_d_NMDA_ProbAMPANMDA_EMS, 1001.1)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {
                    "name": "A2B",
                    "source": "RingA",
                    "target": "RingB",
                    "modoverride": "GABAAB",
                    "synapse_configure":
                    "tau_d_NMDA_ProbAMPANMDA_EMS = 1001.1 tau_r_NMDA_ProbAMPANMDA_EMS = 1002.1",
                },
                {
                    "name": "A2B_delayed",
                    "source": "RingA",
                    "target": "RingB",
                    "modoverride": "GABAAB",
                    "synapse_configure": "tau_d_NMDA_ProbAMPANMDA_EMS = 1003.1",
                },
                {
                    "name": "A2A",
                    "source": "RingA",
                    "target": "RingA",
                    "synapse_configure": "tau_d_NMDA_ProbAMPANMDA_EMS = 1005.1",
                },
                {
                    "name": "ZZZ",
                    "source": "RingA",
                    "target": "RingA",
                    "synapse_configure": "tau_d_NMDA_ProbAMPANMDA_EMS = 1006.1",
                },
            ],
            "conditions": {
                "mechanisms": {
                    "ProbAMPANMDA_EMS": {
                        "tau_d_NMDA": 1007.1
                    },
                },
            },
        },
    },
], indirect=True)
def test_override_globals(create_tmp_simulation_config_file):
    """Tests whether global synapse parameter overrides take effect as expected.

    Key aspects being tested:
    - The global override ignores synapse type, delay, and order.
    - The order of application might depend on the order in the edges file.
    If equal the order in the `connection_overrides` list.
    - The override in the synapse overrides the one in conditions
    """
    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    assert np.isclose(Nd.h.tau_d_NMDA_ProbAMPANMDA_EMS, 1003.1)
    assert np.isclose(Nd.h.tau_r_NMDA_ProbAMPANMDA_EMS, 1002.1)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0},
                {"name": "on", "source": "RingA_Cell0", "target": "RingA", "weight": 0.5,
                 "delay": 5},
            ],
        },
    },
], indirect=True)
def test_partial_reconnect_after_a_full_disconnect(create_tmp_simulation_config_file):
    """Only the reconnected edge, RingA 0->1, is created: no other edge ever gets a weight"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    def netcons(src_pop, src_raw_gid, tgt_pop, tgt_raw_gid):
        src_gid, tgt_gid, edges, selection = utils.get_edge_data(
            nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
        src_cell = nd._pc.gid2cell(src_gid)
        nclist = Nd.cvode.netconlist(src_cell, nd._pc.gid2cell(tgt_gid), "")
        return src_gid, src_cell, nclist, edges, selection

    for pathway in (("RingA", 1, "RingA", 2), ("RingA", 2, "RingA", 0),
                    ("RingB", 1, "RingB", 0), ("RingB", 0, "RingB", 1), ("RingA", 0, "RingB", 0)):
        assert len(netcons(*pathway)[2]) == 0, pathway

    src_gid, _, nclist, edges, selection = netcons("RingA", 0, "RingA", 1)
    utils.check_netcons(src_gid, nclist, edges, selection, weight=0)
    nd.solve(6.0)
    src_gid, src_cell, nclist, edges, selection = netcons("RingA", 0, "RingA", 1)
    utils.check_netcons(src_gid, nclist, edges, selection, weight=0.5,
                        v_init=src_cell.soma[0](0.5).v)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "A2B", "source": "RingA", "target": "RingB", "modoverride": "GABAAB"},
                {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0},
                {"name": "on", "source": "RingA", "target": "RingB", "weight": 1, "delay": 5},
            ],
        },
    },
], indirect=True)
def test_reconnected_synapses_keep_their_modoverride(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(nd, "RingA", 0, "RingB", 0)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    utils.check_netcons(src_gid, nclist, edges, selection, weight=0)
    for nc in nclist:
        assert nc.syn().hname().startswith("ProbGABAAB_EMS[")
        utils.check_synapse(nc.syn(), edges, selection, hname="ProbGABAAB_EMS")


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "A->A", "source": "RingA",
                 "target": "RingA", "weight": 0},
                {"name": "B->B", "source": "RingB",
                 "target": "RingB", "weight": 0.5, "delay": 10}
            ],
        },
    },
], indirect=True)
def test_weight0_not_overridden_warning(create_tmp_simulation_config_file, monkeypatch):

    forbidden_message = "The following connections with Weight=0 are not overridden"
    captured = []

    def fake_handle(_self, record):
        captured.append(record)

    # patch the logger class handle method globally
    monkeypatch.setattr(logging.Logger, "handle", fake_handle)

    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    assert any(forbidden_message in str(r.getMessage()) for r in captured), (
        f"Found forbidden warning: {forbidden_message}"
    )

@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "All->All", "source": "Mosaic",
                 "target": "Mosaic", "weight": 0.5, "delay": 10}
            ],
        },
    },
], indirect=True)
def test_no_overriding_warning(create_tmp_simulation_config_file, monkeypatch):
    forbidden_message = "Delayed connection All->All is not overriding any weight=0 Connection"
    captured = []

    def fake_handle(_self, record):
        captured.append(record)

    # patch the logger class handle method globally
    monkeypatch.setattr(logging.Logger, "handle", fake_handle)

    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    assert any(forbidden_message in str(r.getMessage()) for r in captured), (
        f"Found forbidden warning: {forbidden_message}"
    )


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "M->M0", "source": "Mosaic", "target": "Mosaic", "weight": 0},
                {"name": "M->M1", "source": "Mosaic", "target": "Mosaic", "weight": 1},
                {"name": "M->M2", "source": "Mosaic", "target": "Mosaic", "weight": 2},
            ],
        },
    },
], indirect=True)
def test_overriding_chain_warning(create_tmp_simulation_config_file, monkeypatch):
    """Check that we print hte overriding chain warning"""

    required_messages = [
    "Connection M->M2 takes part in overriding chain:",
    "M->M2  Mosaic -> Mosaic                                      Weight: 2.0      SpontMinis: -",
    "M->M1  Mosaic -> Mosaic                                      Weight: 1.0      SpontMinis: -",
    "(base) M->M0  Mosaic -> Mosaic                                      Weight: 0.0      SpontMinis: -"
    ]
    captured = []

    def fake_handle(_self, record):
        captured.append(record)

    # patch the logger class handle method globally
    monkeypatch.setattr(logging.Logger, "handle", fake_handle)
    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    captured = "\n".join(record.getMessage() for record in captured)

    assert all(msg in captured for msg in required_messages)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "M->M0", "source": "Mosaic", "target": "Mosaic", "weight": 1},
                {"name": "A->A", "source": "RingA", "target": "RingA", "weight": 2},
                {"name": "A->B", "source": "RingA", "target": "RingB", "weight": 1}
            ],
        },
    },
], indirect=True)
def test_overriding_chain_warning2(create_tmp_simulation_config_file, monkeypatch):
    """Check that we print hte overriding chain warning (2)"""
    required_messages = [
    "Connection A->B takes part in overriding chain:",
    "Connection A->A takes part in overriding chain:",
    "A->B  RingA -> RingB                                         Weight: 1.0      SpontMinis: -",
    "(base) M->M0  Mosaic -> Mosaic                                      Weight: 1.0      SpontMinis: -",
    "A->A  RingA -> RingA                                         Weight: 2.0      SpontMinis: -",
    "(base) M->M0  Mosaic -> Mosaic                                      Weight: 1.0      SpontMinis: -"]

    captured = []

    def fake_handle(_self, record):
        captured.append(record)

    # patch the logger class handle method globally
    monkeypatch.setattr(logging.Logger, "handle", fake_handle)
    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)

    captured = "\n".join(record.getMessage() for record in captured)

    assert all(msg in captured for msg in required_messages)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [override],
        },
    }
    for override in (
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0},
        {"name": "A->A", "source": "RingA", "target": "RingA", "weight": 0, "delay": 5},
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA",
         "synapse_configure": "%s.Fac = 1001.1"},
    )
], indirect=True)
def test_edges_outside_overrides_are_created(create_tmp_simulation_config_file):
    """Overrides only adjust the edges they match, so all of RingA's ring 0->1->2->0 is created"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    conf = SimConfig.connections[0]
    for src_raw_gid, tgt_raw_gid in ((0, 1), (1, 2), (2, 0)):
        src_gid, tgt_gid, edges, selection = utils.get_edge_data(
            nd, "RingA", src_raw_gid, "RingA", tgt_raw_gid)
        nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
        zero = src_raw_gid == 0 and conf.weight == 0 and not conf.delay
        utils.check_netcons(src_gid, nclist, edges, selection, weight=0 if zero else 1)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": [
                {"name": "off", "source": "RingA", "target": "RingA", "weight": 0},
                {"name": "on", "source": "RingA", "target": "RingA", "weight": 1, "delay": 5},
            ],
        },
    }
], indirect=True)
def test_disconnect_then_reconnect_creates_the_whole_pathway(create_tmp_simulation_config_file):
    """The whole ring is created at weight 0, and its weights come back at the reconnect"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    ring = ((0, 1), (1, 2), (2, 0))

    def check(weight, after_run=False):
        for src_raw_gid, tgt_raw_gid in ring:
            src_gid, tgt_gid, edges, selection = utils.get_edge_data(
                nd, "RingA", src_raw_gid, "RingA", tgt_raw_gid)
            src_cell = nd._pc.gid2cell(src_gid)
            nclist = Nd.cvode.netconlist(src_cell, nd._pc.gid2cell(tgt_gid), "")
            v_init = {"v_init": src_cell.soma[0](0.5).v} if after_run else {}
            utils.check_netcons(src_gid, nclist, edges, selection, weight=weight, **v_init)

    check(0)
    nd.solve(6.0)
    check(1, after_run=True)


def _ringtest_overrides(*overrides):
    return [{
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": list(overrides),
        },
    }]


FAC_A2A = {"name": "fac", "source": "RingA", "target": "RingA",
           "synapse_configure": "%s.Fac = 1002.1"}


@needs_unset_weight
@pytest.mark.parametrize("create_tmp_simulation_config_file", _ringtest_overrides(
    {"name": "half", "source": "RingA", "target": "RingA", "weight": 0.5}, FAC_A2A,
), indirect=True)
def test_an_override_without_weight_keeps_the_earlier_weight(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(nd, "RingA", 0, "RingA", 1)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    utils.check_netcons(src_gid, nclist, edges, selection, weight=0.5)
    for nc in nclist:
        utils.check_synapse(nc.syn(), edges, selection, facilitation_time=1002.1)


@needs_unset_weight
@pytest.mark.parametrize("create_tmp_simulation_config_file", _ringtest_overrides(
    {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0}, FAC_A2A,
), indirect=True)
def test_an_override_without_weight_does_not_reconnect(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    for src_raw_gid, tgt_raw_gid in ((0, 1), (1, 2), (2, 0)):
        src_gid, tgt_gid, _, _ = utils.get_edge_data(nd, "RingA", src_raw_gid, "RingA", tgt_raw_gid)
        assert len(Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")) == 0


@needs_unset_weight
@pytest.mark.parametrize("create_tmp_simulation_config_file", _ringtest_overrides(
    {"name": "late", "source": "RingA", "target": "RingA", "delay": 5,
     "synapse_configure": "%s.Fac = 1002.1"},
), indirect=True)
def test_a_delayed_override_without_weight_is_ignored(
    create_tmp_simulation_config_file, monkeypatch
):
    captured = []
    monkeypatch.setattr(logging.Logger, "handle", lambda _self, record: captured.append(record))
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    messages = [record.getMessage() for record in captured]
    assert "Connection late has a delay but no weight: ignored" in messages
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(nd, "RingA", 0, "RingA", 1)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    nd.solve(6.0)
    utils.check_netcons(src_gid, nclist, edges, selection, weight=1,
                        v_init=nd._pc.gid2cell(src_gid).soma[0](0.5).v)


@pytest.mark.parametrize("create_tmp_simulation_config_file", _ringtest_overrides(
    {"name": "minis", "source": "RingA", "target": "RingB", "spont_minis": 200},
    {"name": "fac", "source": "RingA", "target": "RingB", "synapse_configure": "%s.Fac = 1002.1"},
), indirect=True)
def test_an_override_without_spont_minis_keeps_the_earlier_rate(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file)
    nclist = Nd.cvode.netconlist("", nd._pc.gid2cell(1000), "")
    assert [nc.srcgid() for nc in nclist] == [0, 1001, -1]


@pytest.mark.parametrize("create_tmp_simulation_config_file", _ringtest_overrides(
    {"name": "slow", "source": "RingA", "target": "RingA", "synapse_delay_override": 1004.1},
    FAC_A2A,
), indirect=True)
def test_an_override_without_delay_override_keeps_the_earlier_one(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(nd, "RingA", 0, "RingA", 1)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    utils.check_netcons(src_gid, nclist, edges, selection, delay=1004.1)


GLU_ATTRIBUTES = {"volume_CR": 0.1, "rho0_GB": 0.0, "Use_d_TM": 0.3, "Use_p_TM": 0.6,
                  "gmax_d_AMPA": 1.0, "gmax_p_AMPA": 2.0, "theta_d": 1.0, "theta_p": 2.0,
                  "conductance_scale_factor": 0.7, "spine_volume": 0.2}


@pytest.fixture
def glu_ringtest_dir(tmp_path):
    """The ringtest, with the edge attributes GluSynapse needs on RingA -> RingA"""
    ring_dir = shutil.copytree(RINGTEST_DIR, tmp_path / "ringtest")
    with h5py.File(ring_dir / "local_edges_A.h5", "r+") as edges_file:
        group = edges_file["edges/RingA__RingA__chemical/0"]
        n_edges = len(group["u_syn"])
        for name, value in GLU_ATTRIBUTES.items():
            # A distinct value per edge, to tell the edges apart
            group[name] = value + 0.01 * np.arange(n_edges)
    return ring_dir


@pytest.fixture
def glu_ringtest_baseconfig(ringtest_baseconfig, glu_ringtest_dir):
    return dict(ringtest_baseconfig, network=str(glu_ringtest_dir / "circuit_config.json"),
                node_sets_file=str(glu_ringtest_dir / "nodesets.json"))


def _glu_overrides(*overrides):
    return [dict(params, simconfig_fixture="glu_ringtest_baseconfig")
            for params in _ringtest_overrides(*overrides)]


def _check_glu_synapses(nd, src_raw_gid, tgt_raw_gid):
    """GluSynapse sets its netcon weights to 1, so check its parameters only"""
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(
        nd, "RingA", src_raw_gid, "RingA", tgt_raw_gid)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    assert len(nclist) == selection.flat_size > 0
    use_d = edges.get_attribute("Use_d_TM", selection)
    for nc in nclist:
        syn = nc.syn()
        assert syn.hname().startswith("GluSynapse[")
        assert syn.Use_d == pytest.approx(use_d[int(syn.synapseID)])


GLU_A2A = {"name": "glu", "source": "RingA", "target": "RingA", "modoverride": "GluSynapse"}
RING_A = ((0, 1), (1, 2), (2, 0))


@pytest.mark.parametrize("create_tmp_simulation_config_file", _glu_overrides(
    GLU_A2A,
    {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0},
    {"name": "on", "source": "RingA", "target": "RingA", "weight": 1, "delay": 5},
), indirect=True)
def test_reconnected_synapses_read_their_modoverride_parameters(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    for src_raw_gid, tgt_raw_gid in RING_A:
        _check_glu_synapses(nd, src_raw_gid, tgt_raw_gid)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    # An earlier block creates the connections
    *_glu_overrides({"name": "all", "source": "Mosaic", "target": "Mosaic", "weight": 0.8},
                    GLU_A2A),
    # An earlier block reads the synapses of the target cells
    *_glu_overrides({"name": "A0", "source": "RingA_Cell0", "target": "RingA",
                     "synapse_configure": "%s.Fac = 1002.1"}, GLU_A2A),
], indirect=True)
def test_a_modoverride_applies_to_connections_an_earlier_block_matches(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    for src_raw_gid, tgt_raw_gid in RING_A:
        _check_glu_synapses(nd, src_raw_gid, tgt_raw_gid)


@pytest.mark.parametrize("create_tmp_simulation_config_file", _glu_overrides(
    {**GLU_A2A, "target": "RingA_Cell0"},
), indirect=True)
def test_connections_outside_a_modoverride_skip_its_parameters(
    create_tmp_simulation_config_file,
):
    """Only the synapses onto RingA cell 0 carry GluSynapse's parameters"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_glu_synapses(nd, 2, 0)
    cell0 = nd.circuits.get_node_manager("RingA").local_nodes.offset
    conns = list(nd.circuits.get_edge_manager("RingA", "RingA").all_connections())
    assert len(conns) == 3
    for conn in conns:
        assert ("Use_d_TM" in conn.synapse_params.dtype.names) == (conn.tgid == cell0), conn


def test_the_reader_reads_the_parameters_of_every_modoverride(glu_ringtest_dir, monkeypatch):
    _ = Nd.h  # Initializes NEURON
    Nd.load_hoc("GluSynapseHelper")
    Nd.h("strdef SpineHelper_NeededAttributes")
    Nd.h.SpineHelper_NeededAttributes = "spine_volume"
    monkeypatch.setattr(type(Nd), "_hocs_loaded", type(Nd)._hocs_loaded | {"SpineHelper"})
    reader = SonataReader(str(glu_ringtest_dir / "local_edges_A.h5"))
    reader.configure_override("GluSynapse")
    reader.configure_override("Spine")
    reader.configure_override(None)
    assert {"Use_d_TM", "spine_volume"} <= set(reader.get_synapse_parameters(1).dtype.names)
    reader.clear_overrides()
    assert not {"Use_d_TM", "spine_volume"} & set(reader.get_synapse_parameters(2).dtype.names)
