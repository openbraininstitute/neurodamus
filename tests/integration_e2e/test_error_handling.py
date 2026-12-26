import pytest

from neurodamus import Node
from neurodamus.core.configuration import SimConfig


def test_handling_neuron_exceptions(USECASE3):
    SONATA_CONF_FILE = str(USECASE3 / "simulation_sonata.json")
    n = Node(SONATA_CONF_FILE)
    n.load_targets()
    SimConfig.settings.circuits["NodeA"].morphologies_dir = str(USECASE3 / "dummy_err_dir")
    with pytest.raises(
        RuntimeError, match="Error from NEURON loading Gid .: emodel: .*, morph: .*"
    ):
        n.create_cells()
