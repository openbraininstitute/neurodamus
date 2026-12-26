"""Connection overrides on 2 ranks.

The ringtest edges are RingA 0->1->2->0, RingB 0<->1 and RingA 0 -> RingB 0.
"""

import pytest
from mpi4py import MPI

from neurodamus import Neurodamus

comm = MPI.COMM_WORLD


def _ringtest(*overrides):
    return {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": "NEURON",
            "node_set": "Mosaic",
            "connection_overrides": list(overrides),
        },
    }


def _all_ranks_weights(nd, src_pop, dst_pop):
    """{(src raw gid, dst raw gid): weight} of the connections of a pathway, on all ranks"""
    src_offset = nd.circuits.get_node_manager(src_pop).local_nodes.offset
    dst_offset = nd.circuits.get_node_manager(dst_pop).local_nodes.offset
    local = {
        (conn.sgid - src_offset, conn.tgid - dst_offset): conn.weight_factor
        for conn in nd.circuits.get_edge_manager(src_pop, dst_pop).all_connections()
    }
    return {edge: weight for rank_weights in comm.allgather(local)
            for edge, weight in rank_weights.items()}


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "ring_a_weights"), [
    pytest.param(
        _ringtest({"name": "A0->A", "source": "RingA_Cell0", "target": "RingA", "weight": 0}),
        {(0, 1): 0, (1, 2): 1, (2, 0): 1}, id="from part of RingA"),
    pytest.param(
        # Every RingA cell of one rank is a target, but not of the other: all ranks create
        _ringtest({"name": "M->A1", "source": "Mosaic", "target": "RingA:oneCell", "weight": 0}),
        {(0, 1): 0, (1, 2): 1, (2, 0): 1}, id="onto part of RingA"),
    pytest.param(
        _ringtest({"name": "A->A", "source": "RingA", "target": "RingA", "weight": 0}),
        {}, id="the whole RingA"),
], indirect=["create_tmp_simulation_config_file"])
@pytest.mark.mpi(ranks=2)
def test_a_single_weight0_override(create_tmp_simulation_config_file, ring_a_weights, mpi_ranks):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    ring_a = nd.circuits.get_node_manager("RingA")
    assert all(comm.allgather(len(ring_a.local_nodes))), "RingA must span both ranks"

    assert _all_ranks_weights(nd, "RingA", "RingA") == ring_a_weights
    assert _all_ranks_weights(nd, "RingB", "RingB") == {(0, 1): 1, (1, 0): 1}
    assert _all_ranks_weights(nd, "RingA", "RingB") == {(0, 0): 1}


OFF = {"name": "off", "source": "Mosaic", "target": "Mosaic", "weight": 0}


@pytest.mark.parametrize(("create_tmp_simulation_config_file", "ring_a_weights"), [
    pytest.param(
        _ringtest(OFF, {"name": "on", "source": "RingA_Cell0", "target": "RingA", "weight": 1,
                        "delay": 5}),
        {(0, 1): 0}, id="delayed, from part of RingA"),
    pytest.param(
        _ringtest(OFF, {"name": "on", "source": "Mosaic", "target": "RingA:oneCell",
                        "weight": 0.5}),
        {(0, 1): 0.5}, id="onto part of RingA"),
    pytest.param(_ringtest(OFF), {}, id="none"),
], indirect=["create_tmp_simulation_config_file"])
@pytest.mark.mpi(ranks=2)
def test_a_reconnect_after_a_full_disconnect(
    create_tmp_simulation_config_file, ring_a_weights, mpi_ranks
):
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    assert _all_ranks_weights(nd, "RingA", "RingA") == ring_a_weights
    assert _all_ranks_weights(nd, "RingB", "RingB") == {}
    assert _all_ranks_weights(nd, "RingA", "RingB") == {}
