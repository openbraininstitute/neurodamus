"""Circuit-only variants reuse the usecase3 SONATA datasets and templates."""

import json
import os

import numpy as np
import pytest

from neurodamus import Neurodamus
from tests.conftest import SIM_DIR, USECASE3
from tests.utils import ReportReader


_EDGELESS_SIMULATION = {"simconfig_fixture": "sonata_config", "extra_config": {
    "run": {"tstop": 5, "dt": 0.025},
    "reports": {"voltage": {
        "type": "compartment", "cells": "Mosaic", "sections": "soma",
        "variable_name": "v", "dt": 0.1, "start_time": 0, "end_time": 5,
    }},
}}


def _use_edgeless_circuit(config_file, tmp_path, edit_node=None):
    """Point the simulation at a copy of the usecase3 circuit without edges.

    `edit_node`, if given, modifies the first node entry of the copied circuit.
    """
    with open(USECASE3 / "circuit_config.json", encoding="utf-8") as fd:
        circuit = json.load(fd)
    # Preserve dataset paths when placing the circuit JSON in the temporary directory.
    for entries in circuit["networks"].values():
        for entry in entries:
            for key in ["nodes_file", "edges_file"]:
                if key in entry:
                    entry[key] = str(USECASE3 / entry[key])
            for population in entry["populations"].values():
                for key in ["morphologies_dir", "biophysical_neuron_models_dir"]:
                    if key in population:
                        population[key] = str(USECASE3 / population[key])
                for key, value in population.get("alternate_morphologies", {}).items():
                    population["alternate_morphologies"][key] = str(USECASE3 / value)
    circuit["networks"]["edges"] = []
    if edit_node is not None:
        edit_node(circuit["networks"]["nodes"][0], tmp_path)
    circuit_file = tmp_path / "circuit_config.json"
    circuit_file.write_text(json.dumps(circuit), encoding="utf-8")
    with open(config_file, encoding="utf-8") as fd:
        simulation = json.load(fd)
    simulation["network"] = str(circuit_file)
    with open(config_file, "w", encoding="utf-8") as fd:
        json.dump(simulation, fd)


def _set_population_key(key, value):
    def edit(node, tmp_path):
        for population in node["populations"].values():
            population[key] = value(tmp_path)
    return edit


@pytest.mark.parametrize("create_tmp_simulation_config_file", [_EDGELESS_SIMULATION],
                         indirect=True)
def test_circuit_without_edges(create_tmp_simulation_config_file, tmp_path):
    _use_edgeless_circuit(create_tmp_simulation_config_file, tmp_path)
    Neurodamus(create_tmp_simulation_config_file).run()
    _check_voltage_report(tmp_path)


@pytest.mark.parametrize("create_tmp_simulation_config_file", [_EDGELESS_SIMULATION],
                         indirect=True)
def test_partial_circuit_without_models_dir(create_tmp_simulation_config_file, tmp_path,
                                            monkeypatch):
    """The emodels are looked up in HOC_LIBRARY_PATH when the circuit doesn't locate them."""
    models_dirs = set()

    def remove_models_dir(node, _tmp_path):
        for population in node["populations"].values():
            models_dirs.add(population.pop("biophysical_neuron_models_dir"))

    _use_edgeless_circuit(create_tmp_simulation_config_file, tmp_path, remove_models_dir)
    circuit_file = tmp_path / "circuit_config.json"
    circuit = json.loads(circuit_file.read_text(encoding="utf-8"))
    circuit["metadata"] = {"status": "partial"}
    circuit_file.write_text(json.dumps(circuit), encoding="utf-8")

    library_path = [*models_dirs, os.environ.get("HOC_LIBRARY_PATH")]
    monkeypatch.setenv("HOC_LIBRARY_PATH", ":".join(filter(None, library_path)))
    Neurodamus(create_tmp_simulation_config_file).run()
    _check_voltage_report(tmp_path)


def _check_voltage_report(tmp_path):
    report = ReportReader(tmp_path / "output/voltage.h5")
    assert set(report.populations) == {"NodeA", "NodeB"}
    for population, (node_ids, data) in report.populations.items():
        assert node_ids == list(range(3 if population == "NodeA" else 2))
        assert data.shape == (50, len(node_ids))
        assert np.isfinite(data.to_numpy()).all()


@pytest.mark.parametrize("create_tmp_simulation_config_file", [_EDGELESS_SIMULATION],
                         indirect=True)
@pytest.mark.parametrize("edit_node, error, message", [
    pytest.param(
        lambda node, tmp_path: node.update(nodes_file=str(tmp_path / "missing_nodes.h5")),
        RuntimeError, "missing_nodes.h5", id="missing-nodes"),
    pytest.param(
        _set_population_key("biophysical_neuron_models_dir",
                            lambda tmp_path: str(tmp_path / "missing_models")),
        RuntimeError, "Can't load HOC library", id="missing-models"),
    pytest.param(
        _set_population_key("alternate_morphologies", lambda tmp_path: {
            "neurolucida-asc": str(tmp_path / "missing_morphologies")}),
        RuntimeError, "Error from NEURON loading Gid", id="missing-morphology"),
])
def test_invalid_circuit_config(create_tmp_simulation_config_file, tmp_path, edit_node, error,
                                message):
    _use_edgeless_circuit(create_tmp_simulation_config_file, tmp_path, edit_node)
    with pytest.raises(error, match=message):
        Neurodamus(create_tmp_simulation_config_file)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"src_dir": str(SIM_DIR / "sscx-v7-plasticity"),
      "simconfig_file": "simulation_config_base.json", "extra_config": {
          "node_set": "small", "run": {"tstop": 5},
          "reports": {"empty": {"type": "compartment", "cells": "small",
              "sections": "soma", "variable_name": "v", "dt": 0.1,
              "start_time": 0, "end_time": 5}},
      }}], indirect=True,
)
def test_empty_simulation_target(create_tmp_simulation_config_file, tmp_path):
    nd = Neurodamus(create_tmp_simulation_config_file)
    assert len(nd.circuits.global_manager.get_final_gids()) == 0
    nd.run()
    assert not (tmp_path / "output/empty.h5").exists()
