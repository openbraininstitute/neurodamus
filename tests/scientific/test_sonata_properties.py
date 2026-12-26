import json
from pathlib import Path

import libsonata

from neurodamus.core.configuration import GlobalConfig, LogLevel, SimConfig
from neurodamus.node import Node

SIM_DIR = Path(__file__).parent.parent.absolute() / "simulations" / "sscx-v7-plasticity"
CONFIG_FILE = SIM_DIR / "simulation_config_base.json"


def _node_with_input(name, stimulus):
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    config.setdefault("inputs", {})[name] = stimulus
    return Node(libsonata.SimulationConfig(json.dumps(config), str(SIM_DIR)))


def test_input_resistance():
    """
    A test of getting input resistance values from SONATA nodes file. BBPBGLIB-806
    """
    # create Node from config
    GlobalConfig.verbosity = LogLevel.VERBOSE
    n = _node_with_input(
        "relativeOU",
        {
            "input_type": "conductance",
            "module": "relative_ornstein_uhlenbeck",
            "delay": 50,
            "duration": 200,
            "reversal": 0,
            "tau": 2.8,
            "mean_percent": 20,
            "sd_percent": 20,
            "node_set": "L5_5cells",
        },
    )

    # setup sim
    n.load_targets()
    n.create_cells()
    n.create_synapses()
    n.enable_stimulus()

    # Ensure we have our targets and loaded cells ok
    target_small = n.target_manager.get_target("L5_5cells")
    cell_manager = n.circuits.get_node_manager("All")
    gids = cell_manager.local_nodes.gids(raw_gids=False)
    assert target_small.nodesets[0].offset == 0
    assert target_small.gid_count() == 5
    assert cell_manager.total_cells == 5
    assert len(cell_manager.local_nodes) == 5
    for gid in range(5):
        assert gid in target_small
        assert gid in gids

    # manually finalize synapse managers (otherwise netcons are not created)
    for syn_manager in n._circuits.all_synapse_managers():
        syn_manager.finalize(SimConfig.settings.run.random_seed)
    n.sim_init()
    n.solve()

    # check spikes
    nspike = sum(len(spikes) for spikes, _ in n._spike_vecs)
    assert nspike == 11


def test_input_resistance_2():
    """
    A test of getting input resistance values from SONATA nodes file. BBPBGLIB-806
    """
    # create Node from config
    GlobalConfig.verbosity = LogLevel.VERBOSE
    n = _node_with_input(
        "relativeSN",
        {
            "input_type": "conductance",
            "module": "relative_shot_noise",
            "delay": 50,
            "duration": 200,
            "reversal": 0,
            "rise_time": 2.8,
            "decay_time": 28,
            "relative_skew": 0.5,
            "mean_percent": 20,
            "sd_percent": 20,
            "node_set": "L5_5cells",
        },
    )

    # setup sim
    n.load_targets()
    n.create_cells()
    n.create_synapses()
    n.enable_stimulus()
    # manually finalize synapse managers (otherwise netcons are not created)
    for syn_manager in n._circuits.all_synapse_managers():
        syn_manager.finalize(SimConfig.settings.run.random_seed)
    n.sim_init()
    n.solve()

    # check spikes
    nspike = sum(len(spikes) for spikes, _ in n._spike_vecs)
    assert nspike == 6
