from dataclasses import replace
from pathlib import Path

import pytest

from neurodamus.core.configuration import GlobalConfig, LogLevel
from neurodamus.io.sonata_config import ConnectionOverride
from neurodamus import Node, resolve_simulation_config
from neurodamus.core import NeuronWrapper as Nd

SIM_DIR = Path(__file__).parent.parent.absolute() / "simulations" / "sscx-v7-plasticity"
CONFIG_FILE = SIM_DIR / "simulation_config_base.json"


@pytest.mark.slow
def test_eager_caching():
    """
    A test of the impact of eager caching of synaptic parameters. BBPBGLIB-813
    """

    # create Node from config
    GlobalConfig.verbosity = LogLevel.VERBOSE
    config = resolve_simulation_config(str(CONFIG_FILE))

    # append Connection blocks programmatically
    # plasticity
    CONN_plast = ConnectionOverride(
        name="plasticity",
        source="pre_L5_PCs",
        destination="post_L5_PC",
        weight=1.0,
        modoverride="GluSynapse",
    )
    # init_I_E
    CONN_i2e = ConnectionOverride(
        name="init_I_E", source="pre_L5_BC", destination="post_L5_PC", weight=1.0
    )
    connections = (*config.settings.connections, CONN_plast, CONN_i2e)
    n = Node(replace(config, settings=replace(config.settings, connections=connections)))
    assert len(n.config.settings.connections) == 2

    # setup sim
    n.load_targets()
    n.create_cells()
    n.create_synapses()
    # manually finalize synapse managers (otherwise netcons are not created)
    for syn_manager in n._circuits.all_synapse_managers():
        syn_manager.finalize(n.config.settings.run.base_seed)
    n.sim_init()  # not really necessary

    # here we get the HOC object for the post cell
    tgt = n._target_manager.get_target("post_L5_PC")
    post_gid = tgt.gids(raw_gids=True)[0]
    post_cell = n.circuits.global_manager.get_cellref(post_gid)
    # here we check that all synaptic delays are rounded to timestep
    # we skip minis netcons (having precell == None)
    delays = [
        nc.delay
        for nc in Nd.h.cvode.netconlist("", post_cell, "")
        if nc.precell() is not None
    ]
    patch_delays = [int(x / Nd.dt + 1e-5) * Nd.dt for x in delays]
    assert delays == patch_delays
