"""Test all configurable parameters of `connection_overrides` in `simulation_config.json`.

Reference:
https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html#connection-overrides
"""

import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.signal import find_peaks

from tests import utils
from tests.conftest import RINGTEST_DIR

from neurodamus.io.sonata_config import _SonataLoader
from neurodamus.io.synapse_reader import SonataReader
from neurodamus import Neurodamus
from neurodamus.node import Node
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.connection import NetConType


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
            utils.check_netcon(nd.config, src_gid, nc_id, nc, edges, selection, **kwargs)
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
            utils.check_netcon(nd.config, src_gid, nc_id, nc, edges, selection,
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
            utils.check_netcon(nd.config, src_gid, nc_id, nc, edges, selection, **kwargs)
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
                {"name": "All->All", "source": "Mosaic", "target": "Mosaic", "weight": 0},
                {"name": "RingA->RingA", "source": "Mosaic",
                 "target": "RingA", "weight": 0.1, "delay": 10},
            ],
        },
    },
], indirect=True)
def test_partial_weight0_override(create_tmp_simulation_config_file):
    """Only RingA gets a weight back, at t=10: only its edges are created"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, dict.fromkeys(RING_A, 0), missing=RINGTEST_EDGES[3:])
    nd.solve(11.0)
    _check_edges(nd, dict.fromkeys(RING_A, 0.1), missing=RINGTEST_EDGES[3:], after_run=True)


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

    forbidden_message = "The following connections with Weight=0 are not overridden,"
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


# Overrides only adjust the edges they match: every other edge is created as in the circuit,
# and an override changes only the fields it sets.
# The ringtest edges are RingA 0->1->2->0, RingB 0<->1 and RingA 0 -> RingB 0.

RINGTEST_EDGES = (
    ("RingA", 0, "RingA", 1),
    ("RingA", 1, "RingA", 2),
    ("RingA", 2, "RingA", 0),
    ("RingB", 0, "RingB", 1),
    ("RingB", 1, "RingB", 0),
    ("RingA", 0, "RingB", 0),
)
RING_A = RINGTEST_EDGES[:3]
A0_TO_A1 = RINGTEST_EDGES[0]


def _ringtest(*overrides, simconfig_fixture="ringtest_baseconfig", **extra_config):
    """The create_tmp_simulation_config_file parameters of the ringtest with these overrides"""
    return {
        "simconfig_fixture": simconfig_fixture,
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": list(overrides),
            **extra_config,
        },
    }


def _netcons(nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid):
    """The netcons of an edge, with the edge data check_netcons compares them to"""
    src_gid, tgt_gid, edges, selection = utils.get_edge_data(
        nd, src_pop, src_raw_gid, tgt_pop, tgt_raw_gid)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    return src_gid, nclist, edges, selection


def _check_edges(nd, weights=None, missing=(), after_run=False, **kwargs):
    """Every ringtest edge but the missing ones is created, with weight weights.get(edge, 1).

    After a run, the netcons hold the voltage of their source cell rather than v_init.
    """
    weights = weights or {}
    for edge in RINGTEST_EDGES:
        src_gid, nclist, edges, selection = _netcons(nd, *edge)
        if edge in missing:
            assert len(nclist) == 0, edge
            continue
        if after_run:
            kwargs["v_init"] = nd._pc.gid2cell(src_gid).soma[0](0.5).v
        utils.check_netcons(nd.config, src_gid, nclist, edges, selection,
                            weight=weights.get(edge, 1), **kwargs)


def _ring_a_connections(nd):
    return list(nd.circuits.get_edge_manager("RingA", "RingA").all_connections())


@pytest.fixture
def ringtest_nodesets_baseconfig(ringtest_baseconfig, tmp_path):
    """The ringtest, with node sets naming RingA by node ids"""
    nodesets = json.loads(Path(ringtest_baseconfig["node_sets_file"]).read_text())
    nodesets["RingA_by_ids"] = {"population": "RingA", "node_id": [0, 1, 2]}
    nodesets["RingA_Cells01"] = {"population": "RingA", "node_id": [0, 1]}
    nodesets_file = tmp_path / "nodesets.json"
    nodesets_file.write_text(json.dumps(nodesets))
    return dict(ringtest_baseconfig, node_sets_file=str(nodesets_file))


@pytest.fixture
def unset_weights(monkeypatch):
    """Leave the weight of the overrides named "unset..." unset.

    libsonata gives an override without weight the weight 1, until
    openbraininstitute/libsonata#76 leaves it unset (None).
    """
    parsed_connects = _SonataLoader.load_connection_overrides

    def without_weights(self):
        return tuple(
            replace(conn, weight=None) if conn.name.startswith("unset") else conn
            for conn in parsed_connects(self)
        )

    monkeypatch.setattr(_SonataLoader, "load_connection_overrides", without_weights)


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "weights"), [
    pytest.param(
        _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA",
                   "synapse_configure": "%s.Fac = 1001.1"}),
        {}, id="synapse_configure on part of RingA"),
    pytest.param(
        _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0}),
        {A0_TO_A1: 0}, id="weight 0 from part of RingA"),
    pytest.param(
        _ringtest({"name": "M->A1", "source": "Mosaic", "target": "RingA:oneCell", "weight": 0}),
        {A0_TO_A1: 0}, id="weight 0 onto part of RingA"),
    pytest.param(
        _ringtest({"name": "A->A1", "source": "RingA", "target": "RingA:oneCell",
                   "weight": 0.5}),
        {A0_TO_A1: 0.5}, id="weight onto part of RingA"),
    pytest.param(
        _ringtest({"name": "A->A", "source": "RingA", "target": "RingA", "weight": 0,
                   "delay": 5}),
        {}, id="delayed weight 0 on RingA"),
    pytest.param(
        _ringtest({"name": "A->B", "source": "RingA", "target": "RingB", "spont_minis": 200}),
        {}, id="spont_minis on the projection"),
    pytest.param(
        _ringtest({"name": "A01->A", "source": "RingA_Cells01", "target": "RingA", "weight": 0},
                  simconfig_fixture="ringtest_nodesets_baseconfig"),
        {A0_TO_A1: 0, RINGTEST_EDGES[1]: 0}, id="weight 0 from two thirds of RingA"),
], indirect=["create_tmp_simulation_config_file"])
def test_edges_outside_the_overrides_are_created(create_tmp_simulation_config_file, weights):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, weights)


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "missing"), [
    pytest.param(
        _ringtest({"name": "M->M", "source": "Mosaic", "target": "Mosaic", "weight": 0}),
        RINGTEST_EDGES, id="Mosaic"),
    pytest.param(
        _ringtest({"name": "A->A", "source": "RingA", "target": "RingA", "weight": 0}),
        RING_A, id="RingA"),
    pytest.param(
        _ringtest({"name": "A->M", "source": "RingA", "target": "Mosaic", "weight": 0}),
        RING_A + RINGTEST_EDGES[5:], id="from RingA"),
    pytest.param(
        _ringtest({"name": "A->A", "source": "RingA_by_ids", "target": "RingA", "weight": 0},
                  simconfig_fixture="ringtest_nodesets_baseconfig"),
        RING_A, id="RingA by node ids"),
], indirect=["create_tmp_simulation_config_file"])
def test_a_single_weight0_override_of_a_whole_population_creates_no_edge(
    create_tmp_simulation_config_file, missing
):
    """The edges would have weight 0 throughout, so they are not created at all"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, missing=missing)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest(
        {"name": "off", "source": "RingA", "target": "RingA", "weight": 0},
        {"name": "on", "source": "RingA", "target": "RingA", "weight": 1, "delay": 5},
    ),
], indirect=True)
def test_disconnect_then_reconnect_creates_the_whole_pathway(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, dict.fromkeys(RING_A, 0))
    nd.solve(6.0)
    _check_edges(nd, after_run=True)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest(
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0},
        inputs={"stim": {"module": "pulse", "input_type": "current_clamp", "delay": 5,
                         "duration": 1, "node_set": "RingA:oneCell",
                         "represents_physical_electrode": True,
                         "amp_start": 10, "width": 1, "frequency": 1}},
    ),
], indirect=True)
def test_edges_outside_the_overrides_carry_spikes(create_tmp_simulation_config_file):
    """RingA cell 1 spikes, and cell 2 responds through the edge 1->2 no override matches"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    ring_a = nd.circuits.get_node_manager("RingA")
    traces = {}
    for raw_gid in (1, 2):
        traces[raw_gid] = Nd.Vector()
        cell = ring_a.get_cell(ring_a.local_nodes.offset + raw_gid)
        traces[raw_gid].record(cell._cellref.soma[0](0.5)._ref_v)
    Nd.finitialize()  # reinit for the recordings to be registered
    nd.run()

    v_rest = traces[2][int(5 / Nd.dt) - 1]  # just before the stimulus, at 5 ms
    assert max(traces[1]) > 0  # the stimulated cell spikes
    assert max(traces[2]) - v_rest > 1  # mV: an EPSP


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "synapses"), [
    pytest.param(_ringtest(), 6, id="no override"),
    pytest.param(
        _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA",
                   "synapse_configure": "%s.Fac = 1001.1"}),
        6, id="override of part of RingA"),
    pytest.param(
        _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0}),
        6, id="weight 0 from part of RingA"),
    pytest.param(
        _ringtest({"name": "A->A", "source": "RingA", "target": "RingA", "weight": 0}),
        3, id="weight 0 on the whole RingA"),
], indirect=["create_tmp_simulation_config_file"])
def test_dry_run_counts_every_edge_created(create_tmp_simulation_config_file, synapses):
    nd = Neurodamus(create_tmp_simulation_config_file, dry_run=True)
    assert sum(nd._dry_run_stats.synapse_counts.values()) == synapses


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "attribute", "value"), [
    pytest.param(
        _ringtest({"name": "minis", "source": "RingA", "target": "RingA", "spont_minis": 200},
                  {"name": "fac", "source": "RingA", "target": "RingA",
                   "synapse_configure": "%s.Fac = 1001.1"}),
        "minis_spont_rate", 200, id="spont_minis kept"),
    pytest.param(
        _ringtest({"name": "minis", "source": "RingA", "target": "RingA", "spont_minis": 200},
                  {"name": "minis2", "source": "Mosaic", "target": "Mosaic", "spont_minis": 100}),
        "minis_spont_rate", 100, id="spont_minis overridden"),
    pytest.param(
        _ringtest({"name": "slow", "source": "RingA", "target": "RingA",
                   "synapse_delay_override": 1004.1},
                  {"name": "fac", "source": "RingA", "target": "RingA",
                   "synapse_configure": "%s.Fac = 1001.1"}),
        "syndelay_override", 1004.1, id="synapse_delay_override kept"),
    pytest.param(
        _ringtest({"name": "slow", "source": "RingA", "target": "RingA",
                   "synapse_delay_override": 1004.1},
                  {"name": "slower", "source": "Mosaic", "target": "Mosaic",
                   "synapse_delay_override": 1005.1}),
        "syndelay_override", 1005.1, id="synapse_delay_override overridden"),
    pytest.param(
        _ringtest({"name": "half", "source": "RingA", "target": "RingA", "weight": 0.5},
                  {"name": "quarter", "source": "Mosaic", "target": "Mosaic", "weight": 0.25}),
        "weight_factor", 0.25, id="weight overridden"),
], indirect=["create_tmp_simulation_config_file"])
def test_an_override_changes_only_the_fields_it_sets(
    create_tmp_simulation_config_file, attribute, value
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    conns = _ring_a_connections(nd)
    assert len(conns) == 3
    for conn in conns:
        assert getattr(conn, attribute) == pytest.approx(value)
    if attribute == "syndelay_override":
        for edge in RING_A:
            src_gid, nclist, edges, selection = _netcons(nd, *edge)
            utils.check_netcons(nd.config, src_gid, nclist, edges, selection, delay=value)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "half", "source": "RingA", "target": "RingA", "weight": 0.5},
              {"name": "unset_fac", "source": "RingA", "target": "RingA",
               "synapse_configure": "%s.Fac = 1001.1"}),
], indirect=True)
def test_an_override_without_weight_keeps_the_earlier_weight(
    unset_weights, create_tmp_simulation_config_file
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, dict.fromkeys(RING_A, 0.5))
    for edge in RING_A:
        _, nclist, edges, selection = _netcons(nd, *edge)
        for nc in nclist:
            utils.check_synapse(nc.syn(), edges, selection, facilitation_time=1001.1)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0},
              {"name": "unset_fac", "source": "RingA", "target": "RingA",
               "synapse_configure": "%s.Fac = 1001.1"}),
], indirect=True)
def test_an_override_without_weight_does_not_reconnect(
    unset_weights, create_tmp_simulation_config_file
):
    """No block gives a weight back after "off", so no edge is created"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, missing=RINGTEST_EDGES)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "unset_fac", "source": "RingA_Cell0", "target": "RingA",
               "synapse_configure": "%s.Fac = 1001.1"}),
], indirect=True)
def test_a_single_override_without_weight_creates_every_edge(
    unset_weights, create_tmp_simulation_config_file
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "half", "source": "RingA", "target": "RingA", "weight": 0.5},
              {"name": "unset_late", "source": "RingA", "target": "RingA", "delay": 5,
               "synapse_configure": "%s.Fac = 1001.1"}),
], indirect=True)
def test_a_delayed_override_without_weight_is_ignored(
    unset_weights, create_tmp_simulation_config_file, monkeypatch
):
    captured = []
    monkeypatch.setattr(logging.Logger, "handle", lambda _self, record: captured.append(record))
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    messages = [record.getMessage() for record in captured]
    assert "Connection unset_late has a delay but no weight: ignored" in messages
    nd.solve(6.0)
    _check_edges(nd, dict.fromkeys(RING_A, 0.5), after_run=True)


# The synapses of a cell are read once, whichever block creates them first: they must carry
# the parameters of every modoverride they may get.

GLU_ATTRIBUTES = {  # Attribute: base value. GluSynapseHelper_NeededAttributes + conductance ratio
    "volume_CR": 0.1, "rho0_GB": 0.0, "Use_d_TM": 0.3, "Use_p_TM": 0.6,
    "gmax_d_AMPA": 1.0, "gmax_p_AMPA": 2.0, "theta_d": 1.0, "theta_p": 2.0,
    "conductance_scale_factor": 0.7, "spine_volume": 0.2,
}
GLU_SYNAPSE_ATTRIBUTES = {  # GluSynapse variable: edge attribute
    "Use_d": "Use_d_TM", "Use_p": "Use_p_TM", "theta_d_GB": "theta_d", "theta_p_GB": "theta_p",
    "rho0_GB": "rho0_GB", "volume_CR": "volume_CR", "gmax_d_AMPA": "gmax_d_AMPA",
    "gmax_p_AMPA": "gmax_p_AMPA",
}
GLU_A_TO_A = {"name": "glu", "source": "RingA", "target": "RingA", "modoverride": "GluSynapse"}


@pytest.fixture
def glu_ringtest_dir(tmp_path):
    """A copy of the ringtest, with the edge attributes GluSynapse needs on RingA -> RingA"""
    ring_dir = shutil.copytree(RINGTEST_DIR, tmp_path / "ringtest")
    with h5py.File(ring_dir / "local_edges_A.h5", "r+") as edges_file:
        group = edges_file["edges/RingA__RingA__chemical/0"]
        n_edges = len(group["u_syn"])
        for name, value in GLU_ATTRIBUTES.items():
            group[name] = value + 0.01 * np.arange(n_edges)  # A distinct value per edge
    return ring_dir


@pytest.fixture
def glu_ringtest_baseconfig(ringtest_baseconfig, glu_ringtest_dir):
    return dict(ringtest_baseconfig, network=str(glu_ringtest_dir / "circuit_config.json"),
                node_sets_file=str(glu_ringtest_dir / "nodesets.json"))


def _glu_ringtest(*overrides):
    return _ringtest(*overrides, simconfig_fixture="glu_ringtest_baseconfig")


def _check_glu_synapses(nd, edge):
    """GluSynapse ignores the netcon weight: check its parameters, from the edge file"""
    _, nclist, edges, selection = _netcons(nd, *edge)
    assert len(nclist) == selection.flat_size > 0
    for nc in nclist:
        syn = nc.syn()
        assert syn.hname().startswith("GluSynapse["), edge
        for variable, attribute in GLU_SYNAPSE_ATTRIBUTES.items():
            expected = edges.get_attribute(attribute, selection)[int(syn.synapseID)]
            assert getattr(syn, variable) == pytest.approx(expected), (edge, variable)


def _reads_glu_parameters(conn):
    return "Use_d_TM" in conn.synapse_params.dtype.names


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    pytest.param(_glu_ringtest(GLU_A_TO_A), id="alone"),
    pytest.param(_glu_ringtest(
        {"name": "all", "source": "Mosaic", "target": "Mosaic", "weight": 0.8}, GLU_A_TO_A,
    ), id="an earlier block creates the connections"),
    pytest.param(_glu_ringtest(
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA",
         "synapse_configure": "%s.Fac = 1001.1"}, GLU_A_TO_A,
    ), id="an earlier block reads the target cells"),
    pytest.param(_glu_ringtest(
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "modoverride": "GABAAB"},
        GLU_A_TO_A,
    ), id="an earlier modoverride creates a connection"),
], indirect=True)
def test_a_modoverride_applies_to_the_connections_it_matches(create_tmp_simulation_config_file):
    """Before, GluSynapse could be built without its parameters, and crash"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    for edge in RING_A:
        _check_glu_synapses(nd, edge)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _glu_ringtest(
        GLU_A_TO_A,
        {"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "modoverride": "GABAAB"},
    ),
], indirect=True)
def test_a_later_modoverride_replaces_an_earlier_one(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _, nclist, edges, selection = _netcons(nd, *A0_TO_A1)
    utils.check_synapses(nclist, edges, selection, hname="ProbGABAAB_EMS")
    for edge in RING_A[1:]:
        _check_glu_synapses(nd, edge)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    pytest.param(_glu_ringtest({**GLU_A_TO_A, "target": "RingA_Cell0"}), id="alone"),
    pytest.param(_glu_ringtest(
        {**GLU_A_TO_A, "target": "RingA_Cell0"},
        {"name": "fac", "source": "RingA", "target": "RingA",
         "synapse_configure": "%s.Fac = 1001.1"},
    ), id="with a later block"),
], indirect=True)
def test_connections_outside_a_modoverride_skip_its_parameters(
    create_tmp_simulation_config_file,
):
    """Only the synapses onto RingA cell 0, from 2, carry GluSynapse's parameters"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_glu_synapses(nd, RING_A[2])
    cell_0 = nd.circuits.get_node_manager("RingA").local_nodes.offset
    conns = _ring_a_connections(nd)
    assert len(conns) == 3
    for conn in conns:
        assert _reads_glu_parameters(conn) == (conn.tgid == cell_0), conn


def test_the_reader_reads_the_parameters_of_every_modoverride(glu_ringtest_dir):
    # A helper needing another attribute, found in the working directory (tmp_path)
    Path("SpineHelper.hoc").write_text(
        'strdef SpineHelper_NeededAttributes\n'
        'SpineHelper_NeededAttributes = "spine_volume"\n'
        'strdef SpineHelper_UHillScaleVariables\n'
        'SpineHelper_UHillScaleVariables = "Use_d_TM"\n'
    )
    _ = Nd.h  # Initializes NEURON
    reader = SonataReader(str(glu_ringtest_dir / "local_edges_A.h5"), "RingA__RingA__chemical")
    reader.configure_override("GluSynapse")
    reader.configure_override("Spine")
    reader.configure_override(None)
    assert reader._extra_scale_vars == ["Use_d_TM", "Use_p_TM"]  # Each once
    assert {"Use_d_TM", "spine_volume"} <= set(reader.get_synapse_parameters(1).dtype.names)

    reader.clear_overrides()
    assert not {"Use_d_TM", "spine_volume"} & set(reader.get_synapse_parameters(2).dtype.names)
    assert reader._extra_scale_vars == []
    # The synapses read before keep the parameters
    assert "Use_d_TM" in reader.get_synapse_parameters(1).dtype.names


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    pytest.param(_glu_ringtest(GLU_A_TO_A), id="modoverride"),
    pytest.param(_glu_ringtest(
        GLU_A_TO_A,
        {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0},
        {"name": "on", "source": "RingA", "target": "RingA", "weight": 1, "delay": 5},
    ), id="reconnect after a disconnect"),
], indirect=True)
def test_the_reader_reads_no_modoverride_parameters_after_creating_the_connections(
    create_tmp_simulation_config_file,
):
    """Later reads, e.g. in the next cycle of a multi-cycle build, need none of them"""
    node = Node(create_tmp_simulation_config_file)
    node.load_targets()
    node.create_cells()
    node.create_synapses()
    reader = node.circuits.get_edge_manager("RingA", "RingA")._synapse_reader
    assert reader._extra_fields == set()
    assert reader._extra_scale_vars == []


# After a block setting weight 0 on every edge of a population (a full disconnect), only the
# edges that a block gives a weight back are created.

OFF = {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0}


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "weights", "later_weights"), [
    pytest.param(
        _ringtest(OFF, {"name": "on", "source": "RingA_Cell0", "target": "RingA",
                        "weight": 0.5, "delay": 5}),
        {A0_TO_A1: 0}, {A0_TO_A1: 0.5}, id="delayed, part of RingA"),
    pytest.param(
        _ringtest(OFF, {"name": "on", "source": "RingA", "target": "RingA", "weight": 0.5}),
        dict.fromkeys(RING_A, 0.5), dict.fromkeys(RING_A, 0.5), id="without delay, RingA"),
    pytest.param(
        _ringtest({"name": "on", "source": "RingA", "target": "RingA", "weight": 2, "delay": 5},
                  OFF),
        dict.fromkeys(RING_A, 0), dict.fromkeys(RING_A, 2), id="delayed, before the disconnect"),
    pytest.param(
        _ringtest(OFF, {"name": "on", "source": "RingA", "target": "RingA", "weight": 1},
                  {**OFF, "name": "off2"},
                  {"name": "on2", "source": "RingA_Cell0", "target": "RingA", "weight": 1,
                   "delay": 5}),
        {A0_TO_A1: 0}, {A0_TO_A1: 1}, id="after the last of two disconnects"),
], indirect=["create_tmp_simulation_config_file"])
def test_a_full_disconnect_creates_only_the_reconnected_edges(
    create_tmp_simulation_config_file, weights, later_weights
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    missing = [edge for edge in RINGTEST_EDGES if edge not in weights]
    _check_edges(nd, weights, missing=missing)
    nd.solve(6.0)
    _check_edges(nd, later_weights, missing=missing, after_run=True)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    pytest.param(_ringtest(OFF), id="alone"),
    pytest.param(_ringtest({"name": "on", "source": "RingA", "target": "RingA", "weight": 2},
                           OFF), id="a weight before the disconnect"),
    pytest.param(_ringtest(OFF, {"name": "on", "source": "RingA", "target": "RingA",
                                 "weight": 0, "delay": 5}), id="a delayed weight 0"),
    pytest.param(_ringtest(OFF, {"name": "on", "source": "RingA", "target": "RingA",
                                 "weight": 1}, {**OFF, "name": "off2"}),
                 id="a weight before a second disconnect"),
], indirect=True)
def test_a_full_disconnect_without_reconnect_creates_no_edge(create_tmp_simulation_config_file):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, missing=RINGTEST_EDGES)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0},
              {"name": "on", "source": "RingA_Cell0", "target": "RingA:oneCell", "weight": 1,
               "delay": 5}),
], indirect=True)
def test_a_partial_reconnect_after_a_partial_disconnect(create_tmp_simulation_config_file):
    """Before, a partial override of a weight-0 block was refused"""
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    _check_edges(nd, {A0_TO_A1: 0})
    nd.solve(6.0)
    _check_edges(nd, after_run=True)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    _ringtest({"name": "A->B", "source": "RingA", "target": "RingB", "modoverride": "GABAAB"},
              OFF, {"name": "on", "source": "RingA", "target": "RingB", "weight": 1, "delay": 5}),
], indirect=True)
def test_reconnected_synapses_keep_the_modoverride_of_a_block_before_the_disconnect(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    a0_to_b0 = RINGTEST_EDGES[5]
    _check_edges(nd, {a0_to_b0: 0}, missing=RINGTEST_EDGES[:5])
    _, nclist, edges, selection = _netcons(nd, *a0_to_b0)
    utils.check_synapses(nclist, edges, selection, hname="ProbGABAAB_EMS")


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    pytest.param(_glu_ringtest(GLU_A_TO_A, OFF, {"name": "on", "source": "RingA",
                                                 "target": "RingA", "weight": 1, "delay": 5}),
                 id="from a block before the disconnect"),
    pytest.param(_glu_ringtest(OFF, {**GLU_A_TO_A, "weight": 1}),
                 id="from the reconnecting block"),
], indirect=True)
def test_reconnected_synapses_read_their_modoverride_parameters(
    create_tmp_simulation_config_file,
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    for edge in RING_A:
        _check_glu_synapses(nd, edge)
    for edge in RINGTEST_EDGES[3:]:
        assert len(_netcons(nd, *edge)[1]) == 0, edge


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "synapses"), [
    pytest.param(_ringtest(OFF), 0, id="disconnect"),
    pytest.param(_ringtest(OFF, {"name": "on", "source": "RingA_Cell0", "target": "RingA",
                                 "weight": 1, "delay": 5}), 1, id="partial reconnect"),
    pytest.param(_ringtest(OFF, {"name": "on", "source": "RingA", "target": "RingA",
                                 "weight": 1}), 3, id="reconnect of RingA"),
], indirect=["create_tmp_simulation_config_file"])
def test_dry_run_counts_only_the_reconnected_edges(create_tmp_simulation_config_file, synapses):
    nd = Neurodamus(create_tmp_simulation_config_file, dry_run=True)
    assert sum(nd._dry_run_stats.synapse_counts.values()) == synapses
