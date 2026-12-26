"""Node gap-junction corrections validated from SONATA reports, without model edits."""

import pickle

import numpy as np
import pytest

from tests.conftest import RINGTEST_DIR
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, expected, calibration",
    [pytest.param(
        {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
            "network": str(RINGTEST_DIR / network), "node_set": "Ring:C",
            "run": {"tstop": 5}, **extra,
            "reports": {"passive": {
                "type": "compartment", "cells": "Ring:C", "sections": "soma",
                "variable_name": "g_pas", "dt": 0.1, "start_time": 0, "end_time": 5,
            }},
        }}, expected, name.startswith("find-holding-current"), id=name,
    ) for name, network, extra, expected in [
        ("node-corrections", "circuit_config_gj_corrections.json", {}, [0.033, 0, 0.044]),
        ("no-electrical-edges", "circuit_config_gj_corrections_no_electrical.json", {},
         [0, 0, 0]),
        ("legacy-precedence", "circuit_config_gj_corrections.json", {"beta_features": {
            "gapjunction_target_population": "RingC", "gjc": 0.2,
            "load_g_pas_file": str(RINGTEST_DIR / "gapjunctions/test_g_pas_passive.hdf5"),
        }}, [0, 0.033, 0]),
        ("legacy-validation", "circuit_config_gj_corrections.json", {"beta_features": {
            "gapjunction_target_population": "RingC", "gjc": 0.2,
            "procedure_type": "validation_sim", "deterministic_stoch": True,
            "load_g_pas_file": str(RINGTEST_DIR / "gapjunctions/test_g_pas_passive.hdf5"),
            "manual_MEComboInfo_file": str(RINGTEST_DIR / "gapjunctions/test_holding_per_gid.hdf5"),
        }}, [0, 0.033, 0]),
        *[(f"find-holding-current-{channels}", "circuit_config_gj_corrections.json",
           {"beta_features": {
               "gapjunction_target_population": "RingC", "gjc": 0.2,
               "procedure_type": "find_holding_current", "remove_channels": channels,
               "vc_amp": str(RINGTEST_DIR / "gapjunctions/test_holding_voltage.hdf5"),
           }}, [0.033, 0, 0.044])
          for channels in ["all", "only_stoch", "only_non_stoch"]],
    ]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_gap_junction_corrections_report(
    create_tmp_simulation_config_file, expected, calibration, tmp_path, run_neurodamus,
):
    run_neurodamus(create_tmp_simulation_config_file)
    report = ReportReader(tmp_path / "output/passive.h5")
    node_ids, data = report.populations["RingC"]
    assert node_ids == [0, 1, 2]
    assert data.size
    np.testing.assert_allclose(data.to_numpy(), np.broadcast_to(expected, data.shape))
    current_file = tmp_path / "output/gap_junction_seclamps/data_for_host_0.p"
    assert current_file.is_file() is calibration
    if calibration:
        with current_file.open("rb") as fd:
            currents = pickle.load(fd)
        assert sorted(currents) == [1, 2]
        for current in currents.values():
            assert len(current) == 51
            assert np.isfinite(current).all()
