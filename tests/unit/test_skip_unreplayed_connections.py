"""Tests of skipping the connections of virtual sources that no replay input can activate"""

import dataclasses
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import libsonata
import numpy as np
import numpy.testing as npt
import pytest

from tests.replay_circuit import (
    BIO_TO_BIO,
    EXT_TO_BIO,
    N_BIO,
    VIRT_CONNECTIONS,
    kept_connections,
    make_replay_circuit,
)

from neurodamus import Neurodamus, node as node_module
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import Feature, SimConfig
from neurodamus.io.sonata_config import ConnectionOverride, ConnectionTypes
from neurodamus.node import Node
from neurodamus.replay import SpikeManager


@pytest.fixture
def circuit(tmp_path):
    return make_replay_circuit(tmp_path)


def virt_connections(sources, targets=range(N_BIO)):
    """The Virt -> Bio connections expected when only `sources` can be activated"""
    return {
        (src, tgt): n_syns
        for (src, tgt), n_syns in VIRT_CONNECTIONS.items()
        if src in sources and tgt in targets
    }


def build(circuit, spikes_files=(), **kwargs):
    config = circuit.write_simulation_config(spikes_files, **kwargs.pop("extra_config", {}))
    kwargs.setdefault("disable_reports", True)
    return Neurodamus(config, **kwargs)


# ----------------------------------------------------------------------
# SpikeManager.read_spiking_gids
# ----------------------------------------------------------------------


def test_read_spiking_gids_unique_and_sorted(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [4, 0, 3, 3], times=(1.0, 2.0, 3.0))
    gids = SpikeManager.read_spiking_gids(spikes_file, "Virt")
    npt.assert_array_equal(gids, [0, 3, 4])
    assert gids.dtype == np.int64


def test_read_spiking_gids_missing_population_is_empty(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [1, 2])
    gids = SpikeManager.read_spiking_gids(spikes_file, "Ext")
    assert gids.dtype == np.int64
    assert len(gids) == 0


def test_read_spiking_gids_missing_file(tmp_path):
    with pytest.raises(RuntimeError):
        SpikeManager.read_spiking_gids(str(tmp_path / "missing.h5"), "Virt")


# ----------------------------------------------------------------------
# Which connections are created
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "replayed",
    [
        [0, 3],  # connections with several synapses are kept whole
        [1, 2, 4, 5],  # sources that connect to several cells
        [3],
        [0, 1, 2, 3, 4, 5],  # all the sources: nothing is skipped
        [7, 9],  # sources without any connection
    ],
)
@pytest.mark.forked
def test_only_replayed_sources_are_connected(circuit, replayed):
    nd = build(circuit, [circuit.spikes_file("spikes", "Virt", replayed)])
    assert kept_connections(nd, "Virt") == virt_connections(replayed)


@pytest.mark.forked
def test_other_populations_are_not_affected(circuit):
    nd = build(circuit, [circuit.spikes_file("spikes", "Virt", [0])])
    # Ext is virtual and never replayed: no connection is created
    assert kept_connections(nd, "Ext") == {}
    # The connections between the real cells are always created
    assert set(kept_connections(nd, "Bio")) == set(BIO_TO_BIO)


@pytest.mark.forked
def test_all_populations_replayed(circuit):
    spikes_files = [
        circuit.spikes_file("virt", "Virt", [0, 1]),
        circuit.spikes_file("ext", "Ext", [1, 2]),
    ]
    nd = build(circuit, spikes_files)
    assert kept_connections(nd, "Virt") == virt_connections([0, 1])
    assert set(kept_connections(nd, "Ext")) == {
        (src, tgt) for src, tgt in EXT_TO_BIO if src in {1, 2}
    }


@pytest.mark.forked
def test_replay_inputs_are_added_up(circuit):
    spikes_files = [
        circuit.spikes_file("first", "Virt", [0]),
        circuit.spikes_file("second", "Virt", [4]),
        circuit.spikes_file("third", "Virt", [0, 5]),  # overlaps with the first
    ]
    nd = build(circuit, spikes_files)
    assert kept_connections(nd, "Virt") == virt_connections([0, 4, 5])


@pytest.mark.forked
def test_no_replay_input_skips_all_virtual_connections(circuit):
    nd = build(circuit)
    assert kept_connections(nd, "Virt") == {}
    assert kept_connections(nd, "Ext") == {}
    assert set(kept_connections(nd, "Bio")) == set(BIO_TO_BIO)


@pytest.mark.forked
def test_inputs_that_are_not_replay_are_ignored(circuit):
    pulse = {
        "module": "pulse",
        "input_type": "current_clamp",
        "delay": 1,
        "duration": 5,
        "node_set": "Bio",
        "represents_physical_electrode": True,
        "amp_start": 1,
        "width": 1,
        "frequency": 50,
    }
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    config = circuit.simulation_config([spikes_file])
    config["inputs"]["pulse"] = pulse
    config_file = circuit.directory / "with_pulse.json"
    config_file.write_text(json.dumps(config))
    nd = Neurodamus(str(config_file), disable_reports=True)
    assert kept_connections(nd, "Virt") == virt_connections([3])


@pytest.mark.forked
def test_replay_spikes_of_another_population_do_not_activate_sources(circuit):
    # The spikes are of a population that is not the source of the projection
    nd = build(circuit, [circuit.spikes_file("ext", "Ext", [0, 1, 2])])
    assert kept_connections(nd, "Virt") == {}
    assert len(kept_connections(nd, "Ext")) == 3


@pytest.mark.forked
def test_kept_synapses_keep_their_ids(circuit):
    """The synapse ids are the rows of the target cell, which seed the random number generators.

    Skipping a connection must not shift the ids of the others.
    """
    nd = build(circuit, [circuit.spikes_file("spikes", "Virt", [3])])
    manager = nd.circuits.get_edge_manager("Virt", "Bio")
    ids = {
        (conn.sgid - manager.src_pop_offset, conn.tgid - manager.target_pop_offset): [
            int(syn_id) for syn_id in conn._synapse_ids
        ]
        for conn in manager.all_connections()
    }
    # The skipped connection (0, 1) is the first row of the cell 1, followed by (3, 1)
    assert ids == {(3, 1): [1, 2, 3]}


# ----------------------------------------------------------------------
# Spontaneous minis
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_minis, inh_minis, cells_with_minis",
    [
        ([0.1, 0.0, 0.0], [0.0, 0.0, 0.0], {0}),
        ([0.0, 0.0, 0.0], [0.0, 0.2, 0.0], {1}),
        ([0.1, 0.0, 0.0], [0.0, 0.2, 0.3], {0, 1, 2}),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], set()),  # zero rates are no minis
    ],
)
@pytest.mark.forked
def test_cells_with_minis_keep_all_their_connections(
    tmp_path, exc_minis, inh_minis, cells_with_minis
):
    circuit = make_replay_circuit(tmp_path, exc_minis=exc_minis, inh_minis=inh_minis)
    nd = build(circuit, [circuit.spikes_file("spikes", "Virt", [3])])
    expected = {
        key: n_syns
        for key, n_syns in VIRT_CONNECTIONS.items()
        if key[1] in cells_with_minis or key[0] == 3
    }
    assert kept_connections(nd, "Virt") == expected
    # The unreplayed Ext population follows the same rule
    expected_ext = {(src, tgt) for src, tgt in EXT_TO_BIO if tgt in cells_with_minis}
    assert set(kept_connections(nd, "Ext")) == expected_ext


# ----------------------------------------------------------------------
# Connection overrides
# ----------------------------------------------------------------------


def override(name="override", source="Virt", target="Bio", **kwargs):
    return {"connection_overrides": [{"name": name, "source": source, "target": target, **kwargs}]}


@pytest.mark.parametrize("rate", [0.01, 5.0])
@pytest.mark.forked
def test_spont_minis_override_keeps_all_connections(circuit, rate):
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(
        circuit,
        [spikes_file],
        extra_config=override(spont_minis=rate),
        restrict_features=[Feature.Replay, Feature.SpontMinis],
    )
    assert kept_connections(nd, "Virt") == VIRT_CONNECTIONS


@pytest.mark.forked
def test_spont_minis_override_of_another_projection_disables_skipping_everywhere(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(
        circuit,
        [spikes_file],
        extra_config=override(source="Ext", spont_minis=0.5),
        restrict_features=[Feature.Replay, Feature.SpontMinis],
    )
    assert kept_connections(nd, "Virt") == VIRT_CONNECTIONS


@pytest.mark.forked
def test_zero_spont_minis_override_still_skips(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(
        circuit,
        [spikes_file],
        extra_config=override(spont_minis=0.0),
        restrict_features=[Feature.Replay, Feature.SpontMinis],
    )
    assert kept_connections(nd, "Virt") == virt_connections([3])


@pytest.mark.forked
def test_disabled_spont_minis_feature_ignores_the_override(circuit):
    """Without the SpontMinis feature neurodamus drops the rate, so there are no minis"""
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(
        circuit,
        [spikes_file],
        extra_config=override(spont_minis=0.5),
        restrict_features=[Feature.Replay],
    )
    assert kept_connections(nd, "Virt") == virt_connections([3])


@pytest.fixture
def some_virt_node_set(circuit):
    """A node set with some of the Virt sources, for the connection overrides to select"""
    node_sets = json.loads(circuit.node_sets_file.read_text())
    node_sets["SomeVirt"] = {"population": "Virt", "node_id": [0, 1, 3]}
    circuit.node_sets_file.write_text(json.dumps(node_sets))


@pytest.mark.parametrize(
    "extra_config, replayed, connected_sources",
    [
        # The override takes all the sources and only skipping reduces the connections
        (override(weight=2.0), [0, 3, 4], {0, 3, 4}),
        # The override selects the sources 0, 1 and 3. Of those only 0 and 3 are replayed
        (override(source="SomeVirt", weight=1.5), [0, 3, 4], {0, 3}),
        # Everything selected by the override is silent
        (override(source="SomeVirt", weight=1.5), [4, 5], set()),
    ],
)
@pytest.mark.forked
def test_connections_created_by_overrides_are_skipped_too(
    circuit, some_virt_node_set, extra_config, replayed, connected_sources
):
    """With connection overrides, the connections are created by group instead of all at once"""
    spikes_file = circuit.spikes_file("spikes", "Virt", replayed)
    nd = build(circuit, [spikes_file], extra_config=extra_config)
    assert kept_connections(nd, "Virt") == virt_connections(connected_sources)


# ----------------------------------------------------------------------
# Other conditions that disable skipping
# ----------------------------------------------------------------------


@pytest.mark.forked
def test_synapse_report_keeps_all_connections(circuit):
    reports = {
        "synapse_report": {
            "type": "synapse",
            "cells": "Bio",
            "variable_name": "g",
            "sections": "all",
            "dt": 0.1,
            "start_time": 0.0,
            "end_time": 10.0,
        }
    }
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(circuit, [spikes_file], extra_config={"reports": reports})
    assert kept_connections(nd, "Virt") == VIRT_CONNECTIONS


@pytest.mark.forked
def test_other_report_types_do_not_disable_skipping(circuit):
    reports = {
        "soma_v": {
            "type": "compartment",
            "cells": "Bio",
            "variable_name": "v",
            "sections": "soma",
            "dt": 0.1,
            "start_time": 0.0,
            "end_time": 10.0,
        }
    }
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(circuit, [spikes_file], extra_config={"reports": reports})
    assert kept_connections(nd, "Virt") == virt_connections([3])


@pytest.mark.forked
def test_replay_feature_disabled_keeps_all_connections(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(circuit, [spikes_file], restrict_features=[Feature.Stimulus])
    assert kept_connections(nd, "Virt") == VIRT_CONNECTIONS


# ----------------------------------------------------------------------
# The rules, exhaustively, on a fake configuration (no simulation is built)
# ----------------------------------------------------------------------

REPORT = libsonata.SimulationConfig.Report.Type
UNKNOWN = "a_future_feature"

# What keeps all the connections, and why. Every member of every category must be either here or
# in the SKIP_COMPATIBLE sets of node.py, so a new one fails the classification tests until someone
# decides. Anything unknown at run time keeps all the connections.
KEEP_ALL_PROJECTIONS = {
    ConnectionTypes.NeuroModulation,  # attaches to the closest existing synapse
    ConnectionTypes.NeuroGlial,  # refers to the synapses of the neurons
    ConnectionTypes.GlioVascular,
    ConnectionTypes.PointProcess,
    ConnectionTypes.Exp2Syn,
}
KEEP_ALL_SYNAPSES = {"GluSynapse", "Exp2Syn"}  # GluSynapse: VDCC current without any event
KEEP_ALL_OVERRIDE_FIELDS = {"spont_minis", "modoverride"}  # compatible for some values only
KEEP_ALL_REPORTS = {REPORT.synapse}

# The mechanism of each compatible synapse helper, all checked to be inert below
INERT_MECHANISMS = {"AMPANMDA": "ProbAMPANMDA_EMS", "GABAAB": "ProbGABAAB_EMS"}


def test_every_projection_type_is_classified():
    assert set(ConnectionTypes) == node_module.SKIP_COMPATIBLE_PROJECTIONS | KEEP_ALL_PROJECTIONS


def test_every_input_is_classified():
    from neurodamus.stimulus_manager import StimulusManager

    assert {"SynapseReplay", *StimulusManager._stim_types} == node_module.SKIP_COMPATIBLE_INPUTS


def test_every_override_field_is_classified():
    fields = {field.name for field in dataclasses.fields(ConnectionOverride)}
    assert fields == node_module.SKIP_COMPATIBLE_OVERRIDE_FIELDS | KEEP_ALL_OVERRIDE_FIELDS


def test_every_report_type_is_classified():
    assert (
        set(REPORT.__members__.values()) == node_module.SKIP_COMPATIBLE_REPORTS | KEEP_ALL_REPORTS
    )


def test_every_synapse_helper_is_classified():
    hoc_dir = Path(node_module.__file__).parent / "data/hoc"
    helpers = {path.stem.removesuffix("Helper") for path in hoc_dir.glob("*Helper.hoc")}
    assert helpers == set(INERT_MECHANISMS) | KEEP_ALL_SYNAPSES
    assert {None, *INERT_MECHANISMS} == node_module.SKIP_COMPATIBLE_SYNAPSES


@pytest.mark.forked
@pytest.mark.parametrize(
    ("mechanism", "inert"),
    [*((mechanism, True) for mechanism in INERT_MECHANISMS.values()), ("GluSynapse", False)],
)
def test_only_inert_synapses_are_skippable(mechanism, inert):
    """Without any event, a skippable synapse carries no current, even on a depolarized cell"""
    section = Nd.Section()
    synapse = getattr(Nd, mechanism)(section(0.5))
    clamp = Nd.SEClamp(section(0.5))
    clamp.dur1, clamp.amp1 = 20.0, 0.0  # mV, where the VDCC of GluSynapse opens
    current = Nd.Vector().record(synapse._ref_i)
    Nd.finitialize(-65)
    Nd.continuerun(20.0)
    assert (current.abs().max() == 0) is inert


@pytest.fixture
def skip(monkeypatch):
    """Evaluate `Node._can_skip_unreplayed_connections` on a compatible fake configuration.

    Returns a function taking the changes to it: projection/input/override/report and the gates.
    """
    conf = {
        "projections": {"virt": {"Type": ConnectionTypes.Synaptic}},
        "stimuli": [{"Name": "replay", "Pattern": "SynapseReplay"}],
        "connections": [],
        "reports": {},
        "cli_options": SimpleNamespace(restrict_features=list(Feature)),
    }
    for name, value in conf.items():
        monkeypatch.setattr(SimConfig, name, value, raising=False)

    def evaluate(projection=None, stim=None, override=None, report=None, **gates):
        if projection is not None:
            SimConfig.projections["other"] = {"Type": projection}
        if stim is not None:
            SimConfig.stimuli.append({"Name": "input", "Pattern": stim})
        if override is not None:
            conn = ConnectionOverride(name="o", source="Virt", destination="Bio", weight=1.0)
            vars(conn).update(override)
            SimConfig.connections.append(conn)
        if report is not None:
            SimConfig.reports["report"] = SimpleNamespace(type=report[0], variable_name=report[1])
        node = SimpleNamespace(_n_cycles=gates.get("n_cycles", 1))
        population = SimpleNamespace(virtual_source=gates.get("virtual", True))
        manager = SimpleNamespace(current_population=population)
        ptype = gates.get("ptype", ConnectionTypes.Synaptic)
        return Node._can_skip_unreplayed_connections(node, ptype, manager)

    return evaluate


CASES = [
    *(({"projection": ptype}, True) for ptype in node_module.SKIP_COMPATIBLE_PROJECTIONS),
    *(({"projection": ptype}, False) for ptype in [*KEEP_ALL_PROJECTIONS, UNKNOWN]),
    *(({"stim": pattern}, True) for pattern in node_module.SKIP_COMPATIBLE_INPUTS),
    ({"stim": UNKNOWN}, False),
    *(({"override": {f: 1.0}}, True) for f in node_module.SKIP_COMPATIBLE_OVERRIDE_FIELDS),
    ({"override": {"spont_minis": 0.0}}, True),
    ({"override": {"spont_minis": 0.1}}, False),
    *(({"override": {"modoverride": h}}, True) for h in node_module.SKIP_COMPATIBLE_SYNAPSES),
    *(({"override": {"modoverride": h}}, False) for h in [*KEEP_ALL_SYNAPSES, UNKNOWN]),
    ({"override": {UNKNOWN: 1.0}}, False),
    *(({"report": (kind, "v")}, True) for kind in node_module.SKIP_COMPATIBLE_REPORTS),
    *(({"report": (kind, "v")}, False) for kind in [*KEEP_ALL_REPORTS, UNKNOWN]),
    ({"report": (REPORT.summation, "i_membrane, IClamp")}, True),  # electrodes are not synapses
    ({"report": (REPORT.compartment, "hh.ina, pas.i")}, True),
    ({"report": (REPORT.compartment, "v, ProbAMPANMDA_EMS.g")}, False),
    ({"report": (REPORT.summation, "ProbGABAAB_EMS")}, False),
    ({"report": (REPORT.compartment, "ExpSyn.i")}, False),  # any NetCon target is a synapse
]


@pytest.mark.parametrize(("change", "skips"), CASES, ids=str)
def test_each_part_of_the_simulation(skip, change, skips):
    assert skip(**change) is skips


def test_everything_compatible_at_once(skip):
    for pattern in node_module.SKIP_COMPATIBLE_INPUTS:
        SimConfig.stimuli.append({"Name": pattern, "Pattern": pattern})
    assert skip(override={"delay": 1.0, "spont_minis": 0.0}, report=(REPORT.lfp, "v"))


@pytest.mark.parametrize("ptype", list(ConnectionTypes))
@pytest.mark.parametrize("virtual", [True, False])
@pytest.mark.parametrize("n_cycles", [1, 2])
@pytest.mark.parametrize("replay", [True, False])
def test_gates(skip, ptype, virtual, n_cycles, replay):
    if not replay:
        SimConfig.cli_options.restrict_features = [Feature.Stimulus]
    expected = ptype == ConnectionTypes.Synaptic and virtual and n_cycles == 1 and replay
    assert skip(ptype=ptype, virtual=virtual, n_cycles=n_cycles) is expected


@pytest.mark.usefixtures("skip")
def test_the_reasons_are_given():
    SimConfig.stimuli.append({"Name": "future", "Pattern": UNKNOWN})
    SimConfig.connections.append(SimpleNamespace(name="plastic", modoverride="GluSynapse"))
    assert node_module.reasons_to_keep_all_connections() == [
        f"input future ({UNKNOWN})",
        "connection override plastic: modoverride GluSynapse",
    ]


def test_drop_silent_ranges_exhaustively():
    """Every set of replayed sources, with and without minis: replayed or minis keep a connection"""
    from neurodamus.connection_manager import ConnectionManagerBase

    sgids = np.array([0, 0, 1, 2, 2, 3])  # four connections, from sources 0, 1, 2, 3
    ranges = [(0, 2), (2, 3), (3, 5), (5, 6)]
    minis_cases = [(None, None), (0.0, 0.0), (0.1, None), (None, 0.1), (0.1, 0.1)]
    subsets = [s for n in range(6) for s in itertools.combinations([0, 1, 2, 3, 9], n)]
    for replayed, (exc, inh) in itertools.product([None, *subsets], minis_cases):
        cell = SimpleNamespace(exc_mini_frequency=exc, inh_mini_frequency=inh)
        manager = SimpleNamespace(
            _cell_manager=SimpleNamespace(get_cell=lambda _, c=cell: c),
            _cur_population=SimpleNamespace(
                replayed_srcs=None if replayed is None else np.array(replayed, dtype="int64")
            ),
        )
        kept = ConnectionManagerBase._drop_silent_ranges(manager, ranges, sgids, 7)
        keeps_all = replayed is None or bool(exc or inh)
        expected = ranges if keeps_all else [r for r in ranges if sgids[r[0]] in replayed]
        assert kept == expected, (replayed, exc, inh)


def test_unrestricted_population_does_not_look_at_the_cell():
    from neurodamus.connection_manager import ConnectionManagerBase

    def fail(_):
        raise AssertionError("The cell must not be looked up")

    manager = SimpleNamespace(
        _cell_manager=SimpleNamespace(get_cell=fail),
        _cur_population=SimpleNamespace(replayed_srcs=None),
    )
    ranges = [(0, 1)]
    assert ConnectionManagerBase._drop_silent_ranges(manager, ranges, np.array([0]), 0) is ranges


@pytest.mark.parametrize(
    ("spikes", "stims", "expected"),
    [
        ({"a": {"Virt": [3, 1, 3]}}, ["a"], [1, 3]),
        ({"a": {"Virt": [1]}, "b": {"Virt": [2, 1]}}, ["a", "b"], [1, 2]),  # the union
        ({"a": {"Other": [1]}}, ["a"], []),  # another population
        ({"a": {"Virt": [1]}}, [], []),  # no replay input
    ],
)
def test_replayed_sources_are_those_of_every_replay_input(tmp_path, spikes, stims, expected):
    from neurodamus.connection_manager import SynapseRuleManager

    paths = {}
    for name, by_population in spikes.items():
        paths[name] = tmp_path / f"{name}.h5"
        with h5py.File(paths[name], "w") as h5:
            for population, ids in by_population.items():
                h5[f"spikes/{population}/node_ids"] = np.array(ids, dtype="uint64")
                h5[f"spikes/{population}/timestamps"] = np.ones(len(ids))
                h5[f"spikes/{population}/timestamps"].attrs["units"] = "ms"
    inputs = [{"Pattern": "SynapseReplay", "SpikeFile": str(paths[name])} for name in stims]
    inputs.append({"Pattern": "Linear", "SpikeFile": str(next(iter(paths.values())))})  # ignored
    manager = SimpleNamespace(_cur_population=SimpleNamespace(src_pop_name="Virt"))
    SynapseRuleManager.skip_unreplayed_connections(manager, inputs)
    npt.assert_array_equal(manager._cur_population.replayed_srcs, expected)


# ----------------------------------------------------------------------
# The simulation is not changed
# ----------------------------------------------------------------------


def run_and_record(nd):
    """Run the simulation recording the voltage of the soma of every cell"""
    manager = nd.circuits.get_node_manager("Bio")
    voltages = {}
    for gid in manager.local_nodes.gids(raw_gids=False):
        voltage = Nd.Vector()
        voltage.record(manager.get_cell(int(gid))._cellref.soma[0](0.5)._ref_v)
        voltages[int(gid)] = voltage
    Nd.finitialize()
    nd.run(cleanup=False)
    return {gid: voltage.as_numpy().copy() for gid, voltage in voltages.items()}


def build_and_run(config, monkeypatch, skip):
    skipper = Node._can_skip_unreplayed_connections
    monkeypatch.setattr(
        Node, "_can_skip_unreplayed_connections", lambda *args: skip and skipper(*args)
    )
    nd = Neurodamus(config, disable_reports=True)
    voltages = run_and_record(nd)
    connections = {pop: kept_connections(nd, pop) for pop in ("Virt", "Ext")}
    nd.clear_model()
    Nd.t = 0.0  # The replay ignores the spikes before the current time
    return voltages, connections


@pytest.mark.parametrize("replayed", [[0, 3], [1, 2, 4], [5]])
@pytest.mark.forked
def test_skipping_does_not_change_the_simulation(circuit, monkeypatch, replayed):
    spikes_file = circuit.spikes_file("spikes", "Virt", replayed, times=(2.0, 5.0, 9.0, 15.0))
    config = circuit.write_simulation_config([spikes_file])

    skipped, skipped_conns = build_and_run(config, monkeypatch, skip=True)
    full, full_conns = build_and_run(config, monkeypatch, skip=False)

    assert skipped_conns["Virt"] == virt_connections(replayed)
    assert full_conns["Virt"] == VIRT_CONNECTIONS
    assert skipped_conns["Ext"] == {}
    assert len(full_conns["Ext"]) == 3
    assert skipped.keys() == full.keys()
    for gid, voltage in full.items():
        npt.assert_array_equal(skipped[gid], voltage)
    # The replay does have an effect
    assert max(np.ptp(voltage) for voltage in full.values()) > 0.5


@pytest.mark.forked
def test_skipping_does_not_change_the_simulation_with_minis(tmp_path, monkeypatch):
    circuit = make_replay_circuit(tmp_path, exc_minis=[0.0, 5.0, 0.0], inh_minis=[0.0, 0.0, 0.0])
    spikes_file = circuit.spikes_file("spikes", "Virt", [0, 4], times=(2.0, 9.0))
    config = circuit.write_simulation_config([spikes_file])

    skipped, skipped_conns = build_and_run(config, monkeypatch, skip=True)
    full, full_conns = build_and_run(config, monkeypatch, skip=False)

    # The cell with minis (1) keeps all its connections. The others lose the silent ones
    assert {tgt for _, tgt in skipped_conns["Virt"]} == {0, 1, 2}
    assert {key for key in skipped_conns["Virt"] if key[1] == 1} == {
        key for key in VIRT_CONNECTIONS if key[1] == 1
    }
    assert len(skipped_conns["Virt"]) < len(full_conns["Virt"])
    for gid, voltage in full.items():
        npt.assert_array_equal(skipped[gid], voltage)


GLUSYNAPSE_OVERRIDE = {
    "name": "plastic",
    "source": "Virt",
    "target": "Bio",
    "weight": 1.0,
    "modoverride": "GluSynapse",
}


@pytest.mark.forked
def test_glusynapse_on_a_virtual_pathway_keeps_all_connections(tmp_path):
    circuit = make_replay_circuit(tmp_path, glusynapse=True)
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    nd = build(circuit, [spikes_file], extra_config={"connection_overrides": [GLUSYNAPSE_OVERRIDE]})
    assert kept_connections(nd, "Virt") == VIRT_CONNECTIONS


@pytest.mark.forked
def test_silent_glusynapses_change_the_simulation(tmp_path, monkeypatch):
    """Why GluSynapse is not skippable: its VDCC current follows the voltage, without any event"""
    circuit = make_replay_circuit(tmp_path, glusynapse=True)
    spikes_file = circuit.spikes_file("spikes", "Virt", [])
    config = circuit.simulation_config([spikes_file], connection_overrides=[GLUSYNAPSE_OVERRIDE])
    config["inputs"]["depolarize"] = {
        "module": "linear",
        "input_type": "current_clamp",
        "amp_start": 5.0,
        "delay": 5.0,
        "duration": 20.0,
        "node_set": "Bio",
    }
    config_file = tmp_path / "simulation_config.json"
    config_file.write_text(json.dumps(config))

    with monkeypatch.context() as patch:
        patch.setattr(node_module, "reasons_to_keep_all_connections", list)  # skip anyway
        skipped, skipped_conns = build_and_run(str(config_file), patch, skip=True)
    full, full_conns = build_and_run(str(config_file), monkeypatch, skip=False)

    assert full_conns["Virt"] == VIRT_CONNECTIONS
    assert skipped_conns["Virt"] == {}
    assert any(not np.array_equal(skipped[gid], voltage) for gid, voltage in full.items())


# ----------------------------------------------------------------------
# Dry run
# ----------------------------------------------------------------------


@pytest.mark.forked
def test_dry_run_still_counts_every_synapse(circuit):
    spikes_file = circuit.spikes_file("spikes", "Virt", [3])
    config = circuit.write_simulation_config([spikes_file])
    nd = Neurodamus(config, dry_run=True, num_target_ranks=1)
    nd.run()
    n_synapses = nd._dry_run_stats.synapse_counts[ConnectionTypes.Synaptic]
    n_total = sum(VIRT_CONNECTIONS.values()) + len(EXT_TO_BIO) + len(BIO_TO_BIO)
    assert n_synapses == pytest.approx(n_total, rel=0.05)
