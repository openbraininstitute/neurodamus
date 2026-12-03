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


def _report_config(simulator):
    report = {
        "type": "compartment_set",
        "variable_name": "v",
        "dt": 1,
        "start_time": 0.0,
        "end_time": 10.0,
    }
    return {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": simulator,
            "run": {"random_seed": 1122, "dt": 0.1, "tstop": 10},
            "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
            "reports": {
                "csA_v": {**report, "compartment_set": "csA"},
                "csB_v": {**report, "compartment_set": "csB"},
            },
        },
    }


# gid and (section_id, x) points of csA (RingA node 1) and csB (RingB node 0, offset 1000)
CS_POINTS = {
    "csA_v": (1, [(0, 0.4), (2, 0.25), (2, 0.5)]),
    "csB_v": (1000, [(0, 0.4), (1, 0.25), (1, 0.5)]),
}


def _merge(per_rank):
    merged = {}
    for d in per_rank:
        for key, value in d.items():
            merged.setdefault(key, []).extend(value)
    return merged


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file", [_report_config("NEURON")], indirect=True
)
@pytest.mark.mpi(ranks=2)
def test_compartment_set_report_neuron(create_tmp_simulation_config_file, mpi_ranks, monkeypatch):
    """Each rank maps its own cells' points, and together they cover the whole set."""
    from mpi4py import MPI as MPI4PY

    from neurodamus.report import Report

    assert MPI.size == mpi_ranks == 2
    mapped = {}
    original_setup = Report.setup

    def setup(self, rep_params, **kw):
        mapped[rep_params.name] = [(p.gid, list(p.sclst_ids)) for p in rep_params.points]
        return original_setup(self, rep_params=rep_params, **kw)

    monkeypatch.setattr(Report, "setup", setup)
    nd = Neurodamus(create_tmp_simulation_config_file)
    nd.run()

    mapped = _merge(MPI4PY.COMM_WORLD.allgather(mapped))
    assert mapped == {
        f"{name}.h5": [(gid, [sid for sid, _x in points])]
        for name, (gid, points) in CS_POINTS.items()
    }


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file", [_report_config("CORENEURON")], indirect=True
)
@pytest.mark.mpi(ranks=2)
def test_compartment_set_report_coreneuron(create_tmp_simulation_config_file, mpi_ranks):
    """report.conf, written by rank 0 alone, lists the points of cells on every rank.

    csA's cell is on rank 1 only, so rank 0 has none of its points.
    """
    from mpi4py import MPI as MPI4PY

    from neurodamus.core.coreneuron_configuration import CoreConfig
    from neurodamus.core.coreneuron_report_config import CoreReportConfig

    assert MPI.size == mpi_ranks == 2
    nd = Neurodamus(create_tmp_simulation_config_file)
    manager = nd.circuits.global_manager
    local_gids = set(manager.get_final_gids())

    # node indices are per rank, so each cell's owner computes them
    expected = {}
    for name, (gid, points) in CS_POINTS.items():
        if gid in local_gids:
            cell = manager.get_cell(gid)
            expected[name] = [(gid, sid, cell.get_sec(sid)(x).node_index()) for sid, x in points]
    owners = MPI4PY.COMM_WORLD.allgather(sorted(expected))
    expected = _merge(MPI4PY.COMM_WORLD.allgather(expected))
    report_conf = (
        CoreReportConfig.load(CoreConfig.report_config_file_save) if MPI.rank == 0 else None
    )
    nd.run()

    assert owners == [["csB_v"], ["csA_v"]]
    if MPI.rank == 0:
        for name, points in expected.items():
            entry = report_conf.reports[f"{name}.h5"]  # named after the output file
            ids = (entry.gids, entry.points_section_ids, entry.points_compartment_ids)
            assert list(zip(*ids, strict=True)) == points


def _one_cell_config(simulator):
    report = {"type": "compartment_set", "variable_name": "v", "dt": 1,
              "start_time": 0.0, "end_time": 10.0}
    return {
        "simconfig_fixture": "ringtest_baseconfig",
        "extra_config": {
            "target_simulator": simulator,
            "run": {"random_seed": 1122, "dt": 0.1, "tstop": 10},
            "node_set": "RingA:oneCell",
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
            "reports": {
                "csA_v": {**report, "compartment_set": "csA"},
                "csB_v": {**report, "compartment_set": "csB"},  # RingB is not simulated
            },
        },
    }


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [_one_cell_config("CORENEURON")],
    indirect=True,
)
@pytest.mark.mpi(ranks=2)
def test_compartment_set_on_a_rank_without_cells_of_its_population(
    create_tmp_simulation_config_file, mpi_ranks
):
    """A rank holding no cell of the set's population gets no point, for inputs and reports.

    CoreNEURON only: point lists and inputs are built the same way for NEURON, which
    test_compartment_set_report_neuron runs with a rank holding no point of csA.

    Only RingA node 1 is simulated, on rank 0. An empty selection does not filter
    CompartmentSet.filtered_iter, so rank 1 would ask for the cells of the whole set.
    csB has no point on any rank: CoreNEURON's report.conf leaves it out.
    """
    from neurodamus.core.configuration import SimConfig
    from neurodamus.core.coreneuron_configuration import CoreConfig
    from neurodamus.core.coreneuron_report_config import CoreReportConfig

    assert MPI.size == mpi_ranks == 2
    nd = Neurodamus(create_tmp_simulation_config_file)
    target_manager = nd.target_manager
    points = target_manager.get_target("Mosaic").get_point_list_from_compartment_set(
        target_manager._cell_manager, target_manager.get_compartment_set("csA")
    )
    assert [p.gid for p in points] == ([1] if MPI.rank == 0 else [])
    if SimConfig.use_coreneuron and MPI.rank == 0:
        reports = CoreReportConfig.load(CoreConfig.report_config_file_save).reports
        assert list(reports) == ["csA_v.h5"]
        assert reports["csA_v.h5"].gids == [1, 1, 1]
    nd.run()
