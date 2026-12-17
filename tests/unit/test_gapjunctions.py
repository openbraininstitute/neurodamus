import re

import numpy as np
import numpy.testing as npt
import pytest

from ..conftest import RINGTEST_DIR
from neurodamus import Neurodamus
from neurodamus.connection_manager import SynapseRuleManager
from neurodamus.core.configuration import SimConfig
from neurodamus.gap_junction import GapJunctionManager

import numpy as np
from scipy.signal import find_peaks



@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "network": str(RINGTEST_DIR / "circuit_config_gj.json"),
                "node_set": "Ring:C",
                "target_simulator": "NEURON",
                "inputs": {
                    "Stimulus": {
                        "module": "pulse",
                        "input_type": "current_clamp",
                        "delay": 5,
                        "duration": 50,
                        "node_set": "Ring:C",
                        "amp_start": 10,
                        "width": 1,
                        "frequency": 50,
                    }
                }
            }
        }
    ],
    indirect=True,
)
def test_gapjunctions_default(create_tmp_simulation_config_file):
    """Test general simulation flow including gap junctions, without any user correction"""

    nd = Neurodamus(create_tmp_simulation_config_file)

    cell_manager = nd.circuits.get_node_manager("RingC")
    offset = cell_manager.local_nodes.offset
    assert offset == 0
    gids = cell_manager.get_final_gids()
    npt.assert_allclose(gids, np.array([0, 1, 2]))

    # chemical connections RingC -> RingC
    chemical_manager = nd.circuits.get_edge_manager("RingC", "RingC", SynapseRuleManager)
    assert len(list(chemical_manager.all_connections())) == 3

    # gap junction connections
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert len(list(gj_manager.all_connections())) == 2
    # Ensure we got our GJ instantiated and bi-directional
    gjs_1 = list(gj_manager.get_connections(post_gids=0, pre_gids=2))
    assert len(gjs_1) == 1
    gjs_2 = list(gj_manager.get_connections(post_gids=2, pre_gids=0))
    assert len(gjs_2) == 1

    # check gap junction parameters values without user correction
    tgt_cellref = cell_manager.getCell(0)
    connection = next(gj_manager.get_connections(post_gids=[2], pre_gids=[0]))
    assert connection.synapses[0].g == 100
    assert tgt_cellref.soma[0](0.5).pas.g == 0
    assert gj_manager.holding_ic_per_gid is None

    # Assert simulation went well
    # Check voltages
    from neuron import h

    tgtvar_vec = h.Vector()
    tgtvar_vec.record(tgt_cellref.soma[0](0.5)._ref_v)
    h.finitialize()  # reinit for the recordings to be registered
    nd.run()

    peaks_pos = find_peaks(tgtvar_vec, prominence=1)[0]
    np.testing.assert_allclose(peaks_pos, [52, 57, 252, 257, 452, 457])


# Gap junction corrections from the nodes file: `gj_g_pas` and `gj_holding_current`
# (nodes_C_gj_corrections.h5: cells 0 and 2, coupled by gap junctions, are corrected; cell 1 is NaN)
def _gj_corrections_config(network="circuit_config_gj_corrections.json", **extra):
    return {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {"network": str(RINGTEST_DIR / network), "node_set": "Ring:C", **extra},
    }


def _assert_g_pas(cellref, value):
    for sec in cellref.all:
        for seg in sec:
            npt.assert_allclose(seg.g_pas, value, rtol=1e-6)


def _assert_template_g_pas(cellref):
    """TestCell.hoc: g_pas = 0 on the soma, 0.001 on the dendrites"""
    for sec in cellref.all:
        for seg in sec:
            assert seg.g_pas == (0 if "soma" in sec.name() else 0.001)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file", [_gj_corrections_config()], indirect=True
)
def test_gap_junction_node_corrections(capsys, create_tmp_simulation_config_file):
    """Corrections from the nodes file are applied when the electrical edges are instantiated"""
    nd = Neurodamus(create_tmp_simulation_config_file)

    cell_manager = nd.circuits.get_node_manager("RingC")
    _assert_g_pas(cell_manager.getCell(0), 0.033)
    _assert_template_g_pas(cell_manager.getCell(1))  # NaN: template value kept
    _assert_g_pas(cell_manager.getCell(2), 0.044)

    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert sorted(gj_manager.holding_ic_per_gid) == [0, 2]
    for gid, amp in ((0, -0.00108486), (2, -0.002)):
        iclamp = gj_manager.holding_ic_per_gid[gid]
        assert iclamp.get_segment().sec == cell_manager.getCell(gid).soma[0]
        npt.assert_allclose(iclamp.delay, 0)
        npt.assert_allclose(iclamp.dur, 9e9)
        npt.assert_allclose(iclamp.amp, amp, rtol=1e-6)

    # gap junction conductances are untouched
    connection = next(gj_manager.get_connections(post_gids=[2], pre_gids=[0]))
    assert connection.synapses[0].g == 100

    assert re.search(
        r"Gap junction node corrections on RingC: gj_g_pas=2 cells, gj_holding_current=2 cells",
        capsys.readouterr().out,
    )
    nd.run()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_gj_corrections_config(network="circuit_config_gj_corrections_no_electrical.json")],
    indirect=True,
)
def test_gap_junction_node_corrections_without_gap_junctions(capsys, create_tmp_simulation_config_file):
    """Without electrical edges the columns are ignored"""
    nd = Neurodamus(create_tmp_simulation_config_file)

    assert nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager) is None
    cell_manager = nd.circuits.get_node_manager("RingC")
    for gid in range(3):
        _assert_template_g_pas(cell_manager.getCell(gid))
    assert "Gap junction node corrections" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_gj_corrections_config(beta_features={"gapjunction_target_population": "RingC", "gjc": 0.2})],
    indirect=True,
)
def test_gap_junction_beta_features_ignored(capsys, create_tmp_simulation_config_file):
    """The removed beta_features gap junction corrections are ignored with a warning"""
    nd = Neurodamus(create_tmp_simulation_config_file)
    assert re.search(
        r"beta_features \['gapjunction_target_population', 'gjc'\] .* are ignored",
        capsys.readouterr().out,
    )
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    connection = next(gj_manager.get_connections(post_gids=[2], pre_gids=[0]))
    assert connection.synapses[0].g == 100  # gjc not applied
    assert sorted(gj_manager.holding_ic_per_gid) == [0, 2]  # node corrections applied


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_gj_corrections_config(beta_features={"some_new_feature": True})],
    indirect=True,
)
def test_other_beta_features_accepted(create_tmp_simulation_config_file):
    """beta_features stays available for other features; node corrections still apply"""
    nd = Neurodamus(create_tmp_simulation_config_file)
    assert SimConfig.beta_features == {"some_new_feature": True}
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert sorted(gj_manager.holding_ic_per_gid) == [0, 2]
