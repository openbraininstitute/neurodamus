"""Fast 2-rank checks of the compartment-set collectives, without a model"""

from collections import defaultdict
from types import SimpleNamespace

import libsonata
import pytest

from neurodamus.core import MPI
from neurodamus.core.coreneuron_report_config import CoreReportConfig, CoreReportConfigEntry
from neurodamus.report_coordinator import ReportCoordinator

CS = libsonata.SimulationConfig.Report.Type.compartment_set


def _entry(name, local_points):
    entry = CoreReportConfigEntry(
        name,
        "t",
        "compartment_set",
        "v",
        "mV",
        "SONATA",
        "Invalid",
        "Invalid",
        0.1,
        0.0,
        1.0,
        buffer_size=8,
        scaling="none",
    )
    entry.local_points = local_points
    return entry


@pytest.mark.mpi(ranks=2)
def test_compartment_set_collectives(mpi_ranks, monkeypatch):
    """One test, as each MPI test starts its own mpirun.

    Warning: only for reports with no point on any rank.
    Gather: rank 0 gets every rank's points, in rank order, even for a report it has none of.
    """
    assert MPI.size == mpi_ranks == 2
    warned = []
    monkeypatch.setattr(
        "neurodamus.report_coordinator.logging.warning",
        lambda msg, *args: "compartment set" in msg and warned.append(args[0]),
    )
    reports_conf = {
        name: SimpleNamespace(type=CS, compartment_set=name)
        for name in ("rank1_only", "empty", "skipped_on_rank0")
    }
    local_points = defaultdict(
        int,
        [
            {"rank1_only": 0, "empty": 0},
            {"rank1_only": 3, "empty": 0, "skipped_on_rank0": 1},
        ][MPI.rank],
    )

    ReportCoordinator._warn_empty_compartment_set_reports(reports_conf, local_points)

    assert warned == ["empty"]

    by_rank = {
        "both": [([0], [0], [10]), ([1, 1], [2, 2], [20, 21])],
        "rank1_only": [([], [], []), ([1001], [1], [30])],
        "rank0_only": [([1000], [0], [40]), ([], [], [])],
        "empty": [([], [], []), ([], [], [])],
    }
    conf = CoreReportConfig()
    for name, points in by_rank.items():
        conf.add_entry(_entry(name, points[MPI.rank]))
    if MPI.rank == 1:  # rank 0 writes report.conf from its own entries only
        conf.add_entry(_entry("no_entry_on_rank0", ([1], [0], [50])))

    conf.gather_compartment_set_points()

    if MPI.rank == 1:
        assert all(entry.gids == [] for entry in conf.reports.values())
        return
    points = {
        name: list(zip(e.gids, e.points_section_ids, e.points_compartment_ids, strict=True))
        for name, e in conf.reports.items()
    }
    assert points == {
        "both": [(0, 0, 10), (1, 2, 20), (1, 2, 21)],
        "rank1_only": [(1001, 1, 30)],
        "rank0_only": [(1000, 0, 40)],
    }
