"""Mixed biophysical/point-process networks with replay and Exp2Syn overrides."""

import pytest

from neurodamus import Neurodamus
from tests.conftest import ALLEN_V1_DIR


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"src_dir": str(ALLEN_V1_DIR)}], indirect=True,
)
def test_mixed_point_process_network(create_tmp_simulation_config_file):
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
