import re

import numpy as np
import numpy.testing as npt
import pytest
import pickle

from ..conftest import RINGTEST_DIR
from neurodamus import Neurodamus
from neurodamus.connection_manager import SynapseRuleManager
from neurodamus.core.configuration import SimConfig
from neurodamus.gap_junction import GapJunctionManager
from pathlib import Path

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
    assert gj_manager.seclamp_per_gid is None

    # Assert simulation went well
    # Check voltages
    from neuron import h

    tgtvar_vec = h.Vector()
    tgtvar_vec.record(tgt_cellref.soma[0](0.5)._ref_v)
    h.finitialize()  # reinit for the recordings to be registered
    nd.run()

    peaks_pos = find_peaks(tgtvar_vec, prominence=1)[0]
    np.testing.assert_allclose(peaks_pos, [52, 57, 252, 257, 452, 457])


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "network": str(RINGTEST_DIR / "circuit_config_gj.json"),
                "node_set": "Ring:C",
                "beta_features": {
                    "gapjunction_target_population": "RingC",
                    "deterministic_stoch": True,
                    "procedure_type": "validation_sim",
                    "gjc": 0.2,
                    "load_g_pas_file": str(
                        RINGTEST_DIR / "gapjunctions" / "test_g_pas_passive.hdf5"
                    ),
                    "manual_MEComboInfo_file": str(
                        RINGTEST_DIR / "gapjunctions" / "test_holding_per_gid.hdf5"
                    )
                }
            }
        }
    ],
    indirect=True,
)
def test_gap_junction_corrections(capsys, create_tmp_simulation_config_file):
    """Test gap junction calibration designed by Oren,
    the steps are similar to the thalamus publication"""

    nd = Neurodamus(create_tmp_simulation_config_file)

    assert SimConfig.settings.beta_features == {
        "gapjunction_target_population": "RingC",
        "deterministic_stoch": True,
        "procedure_type": "validation_sim",
        "gjc": 0.2,
        "load_g_pas_file": str(RINGTEST_DIR / "gapjunctions" / "test_g_pas_passive.hdf5"),
        "manual_MEComboInfo_file": str(RINGTEST_DIR / "gapjunctions" / "test_holding_per_gid.hdf5"),
    }

    # check log
    captured = capsys.readouterr()
    ref = re.compile(
        r"[\s\S]*Load user modification.*(CellDistributor: RingC).*\n"
        r".*Set deterministic = 1 for StochKv\n"
        r".*Set GJc = 0.2 for 2 gap synapses\n"
        r".*Update g_pas to fit 0.2 -.*for 1 cells\n"
        r".*Load holding_ic from manual_MEComboInfoFile.*for 1 cells\n[\s\S]*"
    )
    assert ref.match(captured.out)

    # check gap junction parameters after user correction
    cell_manager = nd.circuits.get_node_manager("RingC")
    tgt_cellref = cell_manager.get_cellref(1)
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    connection = next(gj_manager.get_connections(post_gids=[2], pre_gids=[0]))
    assert connection.synapses[0].g == 0.2
    assert tgt_cellref.soma[0](0.5).pas.g == 0.033
    assert len(gj_manager.holding_ic_per_gid) == 1
    iclamp = gj_manager.holding_ic_per_gid[1]
    assert "IClamp" in iclamp.hname()
    npt.assert_allclose(iclamp.dur, 9e9)
    npt.assert_allclose(iclamp.amp, -0.00108486, rtol=1e-5)
    assert gj_manager.seclamp_per_gid == {}

    # Assert simulation went well, no need to save holding currents for validation_sim
    nd.run()
    assert not (Path(SimConfig.settings.run.output_root) / "gap_junction_seclamps").exists()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "network": str(RINGTEST_DIR / "circuit_config_gj.json"),
                "node_set": "Ring:C",
                "beta_features": {
                    "gapjunction_target_population": "RingC",
                    "remove_channels": "all",
                    "procedure_type": "find_holding_current",
                    "gjc": 0.2,
                    "vc_amp": str(RINGTEST_DIR / "gapjunctions" / "test_holding_voltage.hdf5"),
                }
            }
        }
    ],
    indirect=True,
)
def test_gap_junction_corrections_find_holding_current(capsys, create_tmp_simulation_config_file):
    """Test the step of find_holding_current for the gap junction calibration designed by Oren,
    but not used in the publication
    The holding current data is expected to be saved to a file after the simulation run
    """

    nd = Neurodamus(create_tmp_simulation_config_file)
    assert SimConfig.settings.beta_features == {
        "gapjunction_target_population": "RingC",
        "remove_channels": "all",
        "procedure_type": "find_holding_current",
        "gjc": 0.2,
        "vc_amp": str(RINGTEST_DIR / "gapjunctions" / "test_holding_voltage.hdf5"),
    }

    # check holding current seclamp
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert gj_manager.holding_ic_per_gid == {}
    assert len(gj_manager.seclamp_per_gid) == 2
    assert "SEClamp" in gj_manager.seclamp_per_gid[1].hname()
    seclamp = gj_manager.seclamp_per_gid[1]
    npt.assert_allclose(seclamp.dur1, 9e9)
    npt.assert_allclose(seclamp.amp1, 0.1)
    npt.assert_allclose(seclamp.rs, 0.0000001)

    # Assert simulation went well
    nd.run()

    # check log
    captured = capsys.readouterr()
    ref = re.compile(
        r"[\s\S]*Load user modification.*(CellDistributor: RingC).*\n"
        r".*Set GJc = 0.2 for 2 gap synapses\n"
        r".*Remove channels type = all\n"
        r".*Inject voltage clamps without disabling holding current!\n"
        r".*Inject holding voltages from file.*for 2 cells\n[\s\S]*"
        r".*Save SEClamp currents for gap junction user corrections\n[\s\S]*"
    )
    assert ref.match(captured.out)

    # checked saved holding current data
    outfile = Path(SimConfig.settings.run.output_root) / "gap_junction_seclamps/data_for_host_0.p"
    assert outfile.exists()
    with open(outfile, "rb") as f:
        data = pickle.load(f)
    assert list(data.keys()) == [1, 2]
    assert len(data[1]) == 501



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
    [_gj_corrections_config(beta_features={
        "gapjunction_target_population": "RingC",
        "gjc": 0.2,
        "load_g_pas_file": str(RINGTEST_DIR / "gapjunctions" / "test_g_pas_passive.hdf5"),
    })],
    indirect=True,
)
def test_gap_junction_node_corrections_legacy_precedence(capsys, create_tmp_simulation_config_file):
    """A legacy beta_features file takes precedence over the matching node attribute only"""
    nd = Neurodamus(create_tmp_simulation_config_file)

    # g_pas from the legacy file (cell 1 only), not from gj_g_pas
    cell_manager = nd.circuits.get_node_manager("RingC")
    _assert_template_g_pas(cell_manager.getCell(0))
    _assert_g_pas(cell_manager.getCell(1), 0.033)
    _assert_template_g_pas(cell_manager.getCell(2))
    # holding current from gj_holding_current
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert sorted(gj_manager.holding_ic_per_gid) == [0, 2]

    assert re.search(
        r"Population RingC: gj_g_pas skipped because of beta_features",
        capsys.readouterr().out,
    )


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_gj_corrections_config(beta_features={
        "gapjunction_target_population": "RingC",
        "procedure_type": "find_holding_current",
        "gjc": 0.2,
        "vc_amp": str(RINGTEST_DIR / "gapjunctions" / "test_holding_voltage.hdf5"),
    })],
    indirect=True,
)
def test_gap_junction_node_corrections_find_holding_current(capsys, create_tmp_simulation_config_file):
    """find_holding_current keeps gj_g_pas but does not inject gj_holding_current it measures"""
    nd = Neurodamus(create_tmp_simulation_config_file)

    cell_manager = nd.circuits.get_node_manager("RingC")
    _assert_g_pas(cell_manager.getCell(0), 0.033)
    _assert_g_pas(cell_manager.getCell(2), 0.044)
    gj_manager = nd.circuits.get_edge_manager("RingC", "RingC", GapJunctionManager)
    assert gj_manager.holding_ic_per_gid == {}
    assert len(gj_manager.seclamp_per_gid) == 2

    assert re.search(
        r"Population RingC: gj_holding_current skipped because of beta_features",
        capsys.readouterr().out,
    )
