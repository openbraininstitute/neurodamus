from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from scipy.signal import find_peaks

from neurodamus import Neurodamus
from neurodamus.gap_junction import GapJunctionManager
from neurodamus.node import Node

SIM_DIR = Path(__file__).parent.parent.absolute() / "simulations"


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "src_dir": str(SIM_DIR / "usecase3"),
        "simconfig_file": "simulation_sonata.json"
    }
], indirect=True)
def test_simulation_sonata_config(create_tmp_simulation_config_file):
    config_file = create_tmp_simulation_config_file
    nd = Neurodamus(config_file, disable_reports=True)
    nd.run()

    # compare spikes with refs
    spike_gids = np.array([
        0., 1., 2., 0., 1., 2., 0., 0., 1., 2., 2., 2., 2., 2., 0., 2., 1., 0., 2., 0., 1.
    ])
    timestamps = np.array([
        0.2, 0.3, 0.3, 2.5, 3.4, 4.2, 5.5, 7., 7.4, 8.6, 13.8, 19.6, 25.7, 32., 36.4, 38.5,
        40.8, 42.6, 45.2, 48.3, 49.9
    ])
    obtained_timestamps = nd._spike_vecs[0][0].as_numpy()
    obtained_spike_gids = nd._spike_vecs[0][1].as_numpy()
    npt.assert_allclose(spike_gids, obtained_spike_gids)
    npt.assert_allclose(timestamps, obtained_timestamps)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "src_dir": str(SIM_DIR / "v5_sonata"),
        "simconfig_file": "simulation_config_mini.json"
    }
], indirect=True)
def test_v5_sonata_config(create_tmp_simulation_config_file):
    config_file = create_tmp_simulation_config_file
    nd = Neurodamus(config_file, disable_reports=True)
    nd.run()

    spike_gids = np.array([
        4, 2, 0
    ])
    timestamps = np.array([
        33.425, 37.35, 39.725
    ])

    obtained_timestamps = nd._spike_vecs[0][0].as_numpy()
    obtained_spike_gids = nd._spike_vecs[0][1].as_numpy()
    npt.assert_allclose(spike_gids, obtained_spike_gids)
    npt.assert_allclose(timestamps, obtained_timestamps)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "src_dir": str(SIM_DIR / "v5_gapjunctions"),
        "simconfig_file": "simulation_config.json"
    }
], indirect=True)
@pytest.mark.parametrize("skip_unreplayed", [False, True])
def test_v5_gap_junction(create_tmp_simulation_config_file, monkeypatch, skip_unreplayed):
    from neuron import h
    # The connections of external_default, the virtual population of the cells outside this
    # extracted circuit, cannot fire: no input replays it and the cells have no minis. Neurodamus
    # leaves them out (Node._can_skip_unreplayed_connections), so the connection structure below
    # is only checked with all of them created. Both runs must simulate the same voltages and
    # spikes: the left out connections are silent.
    if not skip_unreplayed:
        monkeypatch.setattr(Node, "_can_skip_unreplayed_connections", lambda *_: False)
    config_file = create_tmp_simulation_config_file
    nd = Neurodamus(config_file, disable_reports=True)

    cell_manager = nd.circuits.get_node_manager("default")
    gids = cell_manager.get_final_gids()
    assert 0 in gids
    assert 1 in gids

    syn_manager = cell_manager.connection_managers["external_default"]  # unnamed population
    syn_manager_2 = nd.circuits.get_edge_manager("external_default", "default")
    assert syn_manager is syn_manager_2
    del syn_manager_2

    if not skip_unreplayed:
        assert syn_manager.connection_count == 509
        assert len(syn_manager._populations) == 1  # connectivity and projections get merged

        cell1_src_gids = np.array([c.sgid for c in syn_manager.get_connections(0)], dtype="int")
        proj_syn_manager = nd.circuits.get_edge_manager(
            "thalamus-proj32-blob_projections", "default"
        )
        projections_src_gids = np.array(
            [c.sgid for c in proj_syn_manager.get_connections(0)], dtype="int"
        )
        assert len(projections_src_gids) == 17
        assert len(cell1_src_gids) == 316
    else:
        assert syn_manager.connection_count == 0

    gj_manager = nd.circuits.get_edge_manager("default", "default", GapJunctionManager)
    # Ensure we got our GJ instantiated and bi-directional
    gjs_1 = list(gj_manager.get_connections(0))
    assert len(gjs_1) == 1
    assert gjs_1[0].sgid == 1
    gjs_2 = list(gj_manager.get_connections(1))
    assert len(gjs_2) == 1
    assert gjs_2[0].sgid == 0

    # P2: Assert simulation went well
    # Check voltages
    c = cell_manager.get_cell(0)
    voltage_vec = h.Vector()
    voltage_vec.record(c._cellref.soma[0](0.5)._ref_v, 0.125)
    h.finitialize()  # reinit for the recordings to be registered

    nd.run()

    # The second order derivate get us the v increase rate (happen after a spike)
    # On a plot we clearly see the peaks. scipy can find them for us
    v = voltage_vec.as_numpy()
    v_increase_rate = np.diff(v, 2)
    v_peaks, _heights = find_peaks(v_increase_rate, 2)
    assert len(v_peaks) == 7

    # SPIKES
    # NOTE: Test assertions should ideally be against irrefutable values. However it is almost
    # impossible to predict when a spike will occur given the complexity of the simulations
    # and the use of random numbers.
    # Please avoid it and use it when the conditions (e.g. replay) are obvious enough for the event
    # to occur
    spikes = nd._spike_vecs[0]
    assert spikes[1].size() == 2
    assert spikes[1][0] == 0
    assert spikes[0][0] == pytest.approx(21.025)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [
    {
        "src_dir": str(SIM_DIR / "v5_gapjunctions"),
        "simconfig_file": "simulation_config.json",
        "extra_config": {
            "conditions": {
                "v_init": -80,
                "extracellular_calcium": 1.1
            }
        }
    }
], indirect=True)
def test_v5_gap_junction_with_conditions(create_tmp_simulation_config_file):
    # Regression test: having condition extracellular_calcium should not fail since
    # gap junctions don't have u_hill_coefficient.
    Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
