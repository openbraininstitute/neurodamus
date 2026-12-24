"""Simulation conditions selected through SONATA, checked on the running model."""

import numpy as np
import pytest

from neurodamus import Neurodamus
from neurodamus.core import NeuronWrapper as Nd
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, variable, expected",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5, **run}, "conditions": conditions,
        "reports": {"voltage": {
            "type": "compartment", "cells": "RingA", "sections": "soma",
            "variable_name": "v", "dt": 0.1, "start_time": 0, "end_time": 5,
        }},
    }}, variable, expected, id=name) for name, run, conditions, variable, expected in [
        ("temperature", {}, {"celsius": 22}, "celsius", 22),
        ("initial-voltage", {}, {"v_init": -80}, "v_init", -80),
        *[(method, {"integration_method": method}, {}, "secondorder", value)
          for method, value in [("crank_nicolson", 1), ("crank_nicolson_ion", 2)]],
        ("gaba-rise-time", {}, {"randomize_gaba_rise_time": True},
         "randomize_Gaba_risetime", "True"),
        ("depleted-synapses", {}, {"mechanisms": {"ProbGABAAB_EMS": {
            "init_depleted": True, "minis_single_vesicle": True,
        }}}, "init_depleted_ProbGABAAB_EMS", 1),
        ("calcium-mismatch", {}, {"extracellular_calcium": 1.2,
            "mechanisms": {"GluSynapse": {"cao_CR": 1.1}}}, "cao_CR_GluSynapse", 1.1),
    ]], indirect=["create_tmp_simulation_config_file"],
)
def test_configured_conditions(create_tmp_simulation_config_file, variable, expected, tmp_path):
    nd = Neurodamus(create_tmp_simulation_config_file)
    assert getattr(Nd, variable) == (expected if isinstance(expected, str) else pytest.approx(expected))
    nd.run()
    report = ReportReader(tmp_path / "output/voltage.h5")
    node_ids, data = report.populations["RingA"]
    assert node_ids == [0, 1, 2] and data.shape == (50, 3)
    assert np.isfinite(data.to_numpy()).all()
    if variable == "v_init":
        np.testing.assert_allclose(data.iloc[0], expected)
