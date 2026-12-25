"""Fast edge cases of compartment-set point lists and their CoreNEURON gather, without a model"""

import json
from collections import defaultdict
from types import SimpleNamespace

import libsonata
import pytest

from neurodamus import target_manager
from neurodamus.core import MPI
from neurodamus.core.coreneuron_report_config import CoreReportConfig, CoreReportConfigEntry
from neurodamus.core.nodeset import PopulationNodes, SelectionNodeSet
from neurodamus.report_coordinator import ReportCoordinator
from neurodamus.target_manager import NodesetTarget, TargetPointList

ReportType = libsonata.SimulationConfig.Report.Type

# node 0: 1 point, node 1: 3 points over 2 sections, node 3: 1 point. Node 2 has none.
CS_POINTS = [[0, 0, 0.5], [1, 0, 0.4], [1, 2, 0.25], [1, 2, 0.5], [3, 1, 0.5]]


@pytest.fixture(autouse=True)
def _clean_populations(monkeypatch):
    PopulationNodes.reset()
    monkeypatch.setattr(target_manager, "Nd", SimpleNamespace(SectionRef=lambda sec: sec))
    yield
    PopulationNodes.reset()


def _compartment_set(population="A", points=CS_POINTS):
    sets = {"cs": {"population": population, "compartment_set": points}}
    return libsonata.CompartmentSets(json.dumps(sets))["cs"]


def _nodeset(population, ids):
    return SelectionNodeSet(list(ids)).register_global(population)


def _target(target_ids, local_ids):
    """Target and local nodes per population: {population: ids}"""
    nodesets = [_nodeset(pop, ids) for pop, ids in target_ids.items()]
    local = [_nodeset(pop, ids) for pop, ids in local_ids.items()]
    return NodesetTarget("t", nodesets, local)


class _CellManager:
    """Fails like the real one for a cell not on this rank"""

    def __init__(self, gids):
        self.gids = set(gids)
        self.asked = []

    def get_cell(self, gid):
        self.asked.append(gid)
        if gid not in self.gids:
            raise KeyError(gid)
        return SimpleNamespace(get_sec=lambda section_id: f"sec{gid}_{section_id}")


def _points(point_list):
    return [(p.gid, p.sclst_ids, p.x) for p in point_list]


ALL_POINTS = [
    (0, [0], [0.5]),
    (1, [0, 2, 2], [0.4, 0.25, 0.5]),
    (3, [1], [0.5]),
]


@pytest.mark.parametrize(
    ("target_ids", "local_ids", "expected"),
    [
        pytest.param({"A": range(4)}, {"A": range(4)}, ALL_POINTS, id="all-local"),
        pytest.param({"A": range(4)}, {"A": [1, 2]}, ALL_POINTS[1:2], id="part-local"),
        pytest.param({"A": range(4)}, {"A": [0, 3]}, [ALL_POINTS[0], ALL_POINTS[2]], id="gaps"),
        pytest.param({"A": range(4)}, {"A": [2]}, [], id="local-cell-not-in-set"),
        # an empty selection does not filter libsonata's filtered_iter
        pytest.param({"A": range(4)}, {"A": []}, [], id="no-local-cell-of-population"),
        pytest.param({"A": range(4)}, {"B": [0]}, [], id="no-local-nodeset-of-population"),
        pytest.param({"A": [0, 2]}, {"A": range(4)}, ALL_POINTS[:1], id="target-subset"),
        pytest.param({"A": [2]}, {"A": range(4)}, [], id="target-misses-set"),
        pytest.param({"B": range(4)}, {"B": range(4)}, [], id="set-population-not-in-target"),
        pytest.param(
            {"A": range(4), "B": range(2)},
            {"A": [1], "B": [0, 1]},
            ALL_POINTS[1:2],
            id="multi-population",
        ),
    ],
)
def test_point_list_holds_only_local_target_cells(target_ids, local_ids, expected):
    target = _target(target_ids, local_ids)
    local_gids = [g for ns in target.local_nodes for g in ns.gids(raw_gids=False)]
    cell_manager = _CellManager(local_gids)

    points = target.get_point_list_from_compartment_set(cell_manager, _compartment_set())

    assert _points(points) == expected
    assert set(cell_manager.asked) <= set(local_gids)
    for p in points:  # one TargetPointList per gid, sections resolved from that gid's cell
        assert p.sclst == [f"sec{p.gid}_{sid}" for sid in p.sclst_ids]


def test_point_list_gids_carry_the_population_offset():
    _nodeset("A", range(1500))  # puts B at offset 2000
    target = _target({"B": range(4)}, {"B": [1, 3]})
    offset = target.nodesets[0].offset
    assert offset == 2000

    points = target.get_point_list_from_compartment_set(
        _CellManager([offset + 1, offset + 3]), _compartment_set("B")
    )

    assert [p.gid for p in points] == [offset + 1, offset + 3]


def test_point_list_needs_local_nodes():
    target = NodesetTarget("t", [_nodeset("A", range(4))], local_nodes=[])
    with pytest.raises(AssertionError, match="Local nodes not set"):
        target.get_point_list_from_compartment_set(_CellManager([]), _compartment_set())


def test_local_gids_unchanged_by_the_shared_helper():
    target = _target({"A": range(4), "B": range(3)}, {"A": [1, 3], "B": [2]})
    offset_b = target.nodesets[1].offset

    assert list(target.get_local_gids()) == [1, 3, offset_b + 2]
    assert list(target.make_subtarget("B").get_local_gids(raw_gids=True)) == [2]
    assert list(_target({"A": range(4)}, {"B": [0]}).get_local_gids()) == []
    with pytest.raises(AssertionError, match="Multiple populations"):
        target.get_local_gids(raw_gids=True)


# --- CoreNEURON report.conf ---


def _entry(name, report_type="compartment_set", local_points=None, gids=None):
    entry = CoreReportConfigEntry(
        name,
        "t",
        report_type,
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
    if local_points is not None:
        entry.local_points = local_points
    if gids is not None:
        entry.set_gids(gids)
    return entry


def _conf(*entries):
    conf = CoreReportConfig()
    for entry in entries:
        conf.add_entry(entry)
    conf.set_pop_offsets({"A": 0})
    return conf


def _as_points(entry):
    return list(
        zip(entry.gids, entry.points_section_ids, entry.points_compartment_ids, strict=True)
    )


@pytest.fixture
def other_ranks(monkeypatch):
    """Pretend to be `rank` of a run, the other ranks having sent `others` to py_gather"""
    _ = MPI.size  # init the ParallelContext before patching
    sent = {}

    def setup(rank, others):
        monkeypatch.setattr(type(MPI), "_rank", rank)

        def py_gather(local, root):
            assert root == 0
            sent["local"] = local
            return [local, *others] if rank == 0 else None

        monkeypatch.setattr(MPI, "py_gather", py_gather, raising=False)
        return sent

    return setup


def test_gather_concatenates_ranks_in_order(other_ranks):
    conf = _conf(
        _entry("cs", local_points=([0], [0], [10])),
        _entry("soma", report_type="compartment", gids=[0, 1, 1000]),
        _entry("only_others", local_points=([], [], [])),
        _entry("empty", local_points=([], [], [])),
    )
    other_ranks(
        0,
        [
            {
                "cs": ([1, 1], [0, 2], [11, 12]),
                "only_others": ([1000], [3], [13]),
                "empty": ([], [], []),
            },
            {},  # a rank without cells creates no report entry
            {"cs": ([2], [1], [14]), "empty": ([], [], [])},
        ],
    )

    conf.gather_compartment_set_points()

    assert list(conf.reports) == ["cs", "soma", "only_others"]
    assert _as_points(conf.reports["cs"]) == [(0, 0, 10), (1, 0, 11), (1, 2, 12), (2, 1, 14)]
    assert _as_points(conf.reports["only_others"]) == [(1000, 3, 13)]
    assert conf.reports["soma"].gids == [0, 1, 1000]


def test_gather_sends_only_compartment_sets_and_leaves_other_ranks_as_they_are(other_ranks):
    conf = _conf(
        _entry("cs", local_points=([5], [0], [3])),
        _entry("empty", local_points=([], [], [])),
        _entry("soma", report_type="compartment", gids=[5]),
    )
    sent = other_ranks(1, [])

    conf.gather_compartment_set_points()

    assert sent["local"] == {"cs": ([5], [0], [3]), "empty": ([], [], [])}
    assert list(conf.reports) == ["cs", "empty", "soma"]
    assert conf.reports["cs"].gids == []


def test_gather_on_one_rank_then_dump_and_load(tmp_path):
    conf = _conf(
        _entry("empty", local_points=([], [], [])),
        _entry("cs", local_points=([5, 5, 7], [0, 2, 1], [3, 7, 9])),
        _entry("soma", report_type="compartment", gids=[5, 7]),
    )

    conf.gather_compartment_set_points()
    conf.dump(tmp_path / "report.conf")
    loaded = CoreReportConfig.load(tmp_path / "report.conf")

    assert list(loaded.reports) == ["cs", "soma"]
    assert _as_points(loaded.reports["cs"]) == [(5, 0, 3), (5, 2, 7), (7, 1, 9)]
    assert loaded.reports["soma"].gids == [5, 7]


def test_gather_with_only_an_empty_report_writes_no_report(tmp_path):
    conf = _conf(_entry("empty", local_points=([], [], [])))

    conf.gather_compartment_set_points()
    conf.dump(tmp_path / "report.conf")

    assert CoreReportConfig.load(tmp_path / "report.conf").reports == {}


def test_entry_from_report_params_keeps_compartment_set_points_local():
    def sec_ref(node_index):
        return SimpleNamespace(sec=lambda x: SimpleNamespace(node_index=lambda: node_index(x)))

    point = TargetPointList(7)
    point.append(0, sec_ref(lambda _x: 100), 0.5)
    point.append(2, sec_ref(lambda x: 200 + int(x * 10)), 0.25)
    rep_params = SimpleNamespace(
        name="cs.h5",
        target=SimpleNamespace(name="Mosaic"),
        type=ReportType.compartment_set,
        report_on="v",
        unit="mV",
        format="SONATA",
        sections=libsonata.SimulationConfig.Report.Sections.invalid,
        compartments=libsonata.SimulationConfig.Report.Compartments.invalid,
        dt=0.1,
        start=0.0,
        end=1.0,
        buffer_size=8,
        scaling=libsonata.SimulationConfig.Report.Scaling.none,
        method=libsonata.SimulationConfig.Report.Method.by_cell,
        points=[point],
    )

    entry = CoreReportConfigEntry.from_report_params(rep_params)

    assert entry.gids == []  # set by gather_compartment_set_points
    assert entry.local_points == ([7, 7], [0, 2], [100, 202])
    assert "local_points" not in repr(entry)


def test_update_file_skips_only_missing_reports_allowed_to_be(tmp_path):
    path = tmp_path / "report.conf"
    _conf(_entry("soma", report_type="compartment", gids=[1])).dump(path)
    substitutions = {"soma": {"end_time": 5.0}, "empty": {"end_time": 5.0}}

    CoreReportConfig.update_file(path, substitutions, missing_ok={"empty", "soma"})

    assert CoreReportConfig.load(path).reports["soma"].end_time == 5.0
    with pytest.raises(KeyError):
        CoreReportConfig.update_file(path, substitutions, missing_ok={"other"})


def test_warning_for_compartment_set_reports_with_no_points(monkeypatch):
    warned = []
    monkeypatch.setattr(
        "neurodamus.report_coordinator.logging.warning",
        lambda msg, *args: "compartment set" in msg and warned.append(args),
    )
    reports_conf = {
        "with_points": SimpleNamespace(type=ReportType.compartment_set, compartment_set="a"),
        "no_points": SimpleNamespace(type=ReportType.compartment_set, compartment_set="b"),
        "skipped": SimpleNamespace(type=ReportType.compartment_set, compartment_set="c"),
        "soma": SimpleNamespace(type=ReportType.compartment, compartment_set=None),
    }
    # a report this rank skipped (no cells) is absent: enable_reports passes a defaultdict
    local_points = defaultdict(int, {"with_points": 2, "no_points": 0})

    ReportCoordinator._warn_empty_compartment_set_reports(reports_conf, local_points)

    assert warned == [("no_points", "b"), ("skipped", "c")]
