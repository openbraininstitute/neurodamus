import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus import Neurodamus
from neurodamus.core import MPI


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "target_simulator": "NEURON",
                "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
                "inputs": {
                    "Stimulus": {
                        "module": "pulse",
                        "input_type": "current_clamp",
                        "represents_physical_electrode": True,
                        "amp_start": 3,
                        "width": 10,
                        "frequency": 50,
                        "delay": 0,
                        "duration": 50,
                        "compartment_set": "csA",
                    },
                },
            },
        }
    ],
    indirect=True,
)
@pytest.mark.mpi(ranks=2)
def test_compartment_set_cells_on_other_ranks(create_tmp_simulation_config_file, mpi_ranks):
    """Each rank only gets the points of its own cells.

    csA is on RingA node 1, which lives on rank 1 only.
    """
    assert MPI.size == mpi_ranks == 2
    nd = Neurodamus(create_tmp_simulation_config_file, disable_reports=True)
    target_manager = nd.target_manager
    target = target_manager.get_target("Mosaic")
    local_gids = set(nd.circuits.global_manager.get_final_gids())

    for name, gid, section_ids in (("csA", 1, [0, 2, 2]), ("csB", 1000, [0, 1, 1])):
        points = target.get_point_list_from_compartment_set(
            target_manager._cell_manager, target_manager.get_compartment_set(name)
        )
        if gid in local_gids:
            assert [p.gid for p in points] == [gid]
            assert points[0].sclst_ids == section_ids
        else:
            assert len(points) == 0
