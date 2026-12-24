"""SONATA output naming and spike sorting without command-line overrides."""

import h5py
import numpy as np
import pytest

from neurodamus import Neurodamus
from neurodamus.core.configuration import ConfigurationError


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, order",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "target_simulator": simulator, "run": {"tstop": 10},
        "output": {"output_dir": ".", "spikes_file": "events.h5",
                   "spikes_sort_order": order, "log_file": "named.log"},
        "inputs": {"pulse": {
            "module": "pulse", "input_type": "current_clamp", "node_set": "RingA",
            "amp_start": 10, "frequency": 50, "width": 1, "delay": 1, "duration": 5,
        }},
    }}, order, id=f"{simulator}-{order}") for simulator in ["NEURON", "CORENEURON"]
     for order in ["none", "by_time"]], indirect=["create_tmp_simulation_config_file"],
)
def test_spike_output_config(create_tmp_simulation_config_file, order, tmp_path):
    Neurodamus(create_tmp_simulation_config_file).run()
    assert (tmp_path / "named.log").is_file()
    assert not (tmp_path / "out.h5").exists()
    with h5py.File(tmp_path / "events.h5") as spikes:
        count = 0
        for population in spikes["spikes"].values():
            times = population["timestamps"][:]
            assert len(times) == len(population["node_ids"])
            assert np.isfinite(times).all()
            count += len(times)
            if order == "by_time":
                assert np.all(np.diff(times) >= 0)
        assert count > 0


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "output": {"spikes_sort_order": "by_id"},
    }}], indirect=True,
)
def test_unsupported_spike_sorting(create_tmp_simulation_config_file):
    with pytest.raises(ConfigurationError, match="Unsupported spikes sort order by_id"):
        Neurodamus(create_tmp_simulation_config_file)
