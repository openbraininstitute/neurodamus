"""Compartment modifications outside the configured circuit are harmless."""

import numpy as np
import pytest

from neurodamus import Neurodamus
from tests.conftest import RINGTEST_DIR
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "network": str(RINGTEST_DIR / "circuit_config_RingB.json"), "node_set": "RingB",
        "run": {"tstop": 5},
        "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
        "conditions": {"modifications": [{"name": "absent_population", "type": "compartment_set",
            "compartment_set": "csA", "section_configure": "cm = 2"}]},
        "reports": {"capacitance": {"type": "compartment", "cells": "RingB", "sections": "soma",
            "variable_name": "cm", "dt": 0.1, "start_time": 0, "end_time": 5}},
    }}], indirect=True,
)
def test_modification_of_absent_population(create_tmp_simulation_config_file, tmp_path):
    Neurodamus(create_tmp_simulation_config_file).run()
    report = ReportReader(tmp_path / "output/capacitance.h5")
    node_ids, data = report.populations["RingB"]
    assert node_ids == [0, 1] and data.shape == (50, 2)
    np.testing.assert_allclose(data.to_numpy(), 1)
