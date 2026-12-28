"""Mixed biophysical/point-process networks with replay and Exp2Syn overrides."""

import json
from pathlib import Path

import libsonata
import numpy as np
import pytest

from neurodamus import Neurodamus
from tests.conftest import ALLEN_V1_DIR
from tests.utils import ReportReader


def _spikes(output_dir):
    reader = libsonata.SpikeReader(output_dir / "out.h5")
    return {name: sorted(reader[name].get()) for name in reader.get_population_names()}


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"src_dir": str(ALLEN_V1_DIR)}], indirect=True,
)
def test_mixed_point_process_network(create_tmp_simulation_config_file, tmp_path,
                                     run_neurodamus):
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.get_edge_manager("RingA", "RingB")
    connections = [nc for connection in manager.get_connections(1000, 0)
                   for nc in connection._netcons]
    assert len(connections) == 1
    connection = connections[0]
    assert connection.srcgid() == 0
    assert connection.weight[0] == pytest.approx(500)
    assert connection.delay == pytest.approx(3)
    assert connection.threshold == pytest.approx(-30)
    replay = connection.synlist()[2]
    assert replay.pre().hname() == "VecStim[0]"
    assert replay.weight[0] == pytest.approx(500)
    nd.run()

    voltage = ReportReader(tmp_path / "output/compartment_report.h5")
    assert voltage.populations
    for _, data in voltage.populations.values():
        assert data.size
        assert np.isfinite(data.to_numpy()).all()
    spikes = _spikes(tmp_path / "output")
    assert spikes.get("RingB"), "the point-process population should spike"

    # Rerun with the A->B override's weight set to 0 (the Exp2Syn modoverrides are required
    # for this circuit to load at all). The default edge weight is already suprathreshold for
    # the point neurons, so dropping the override would not change their spikes; zeroing it
    # shows that the override's weight is what drives RingB, and through B->A, RingA.
    config_file = Path(create_tmp_simulation_config_file)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    for override in config["connection_overrides"]:
        if override["name"] == "A->B":
            override["weight"] = 0
    config.setdefault("output", {})["output_dir"] = "control"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    run_neurodamus(config_file)
    assert not _spikes(tmp_path / "control").get("RingB")
    assert not voltage.allclose(ReportReader(tmp_path / "control/compartment_report.h5"))
