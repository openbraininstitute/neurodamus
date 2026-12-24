from dataclasses import replace

import pytest

from neurodamus import Node, resolve_simulation_config


def test_handling_neuron_exceptions(USECASE3):
    config = resolve_simulation_config(USECASE3 / "simulation_sonata.json")
    circuits = dict(config.settings.circuits)
    circuits["NodeA"] = replace(circuits["NodeA"], morphologies_dir=str(USECASE3 / "dummy_err_dir"))
    n = Node(replace(config, settings=replace(config.settings, circuits=circuits)))
    n.load_targets()
    with pytest.raises(
        RuntimeError, match="Error from NEURON loading Gid .: emodel: .*, morph: .*"
    ):
        n.create_cells()
