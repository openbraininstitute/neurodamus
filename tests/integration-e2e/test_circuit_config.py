"""Circuit-only variants reuse the usecase3 SONATA datasets and templates."""

import json

import numpy as np
import pytest

from neurodamus import Neurodamus
from tests.conftest import USECASE3
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [{"simconfig_fixture": "sonata_config", "extra_config": {
        "run": {"tstop": 5, "dt": 0.025},
        "reports": {"voltage": {
            "type": "compartment", "cells": "Mosaic", "sections": "soma",
            "variable_name": "v", "dt": 0.1, "start_time": 0, "end_time": 5,
        }},
    }}], indirect=True,
)
def test_circuit_without_edges(create_tmp_simulation_config_file, tmp_path):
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
    circuit_file = tmp_path / "circuit_config.json"
    circuit_file.write_text(json.dumps(circuit), encoding="utf-8")
    with open(create_tmp_simulation_config_file, encoding="utf-8") as fd:
        simulation = json.load(fd)
    simulation["network"] = str(circuit_file)
    with open(create_tmp_simulation_config_file, "w", encoding="utf-8") as fd:
        json.dump(simulation, fd)
    Neurodamus(create_tmp_simulation_config_file).run()
    report = ReportReader(tmp_path / "output/voltage.h5")
    assert set(report.populations) == {"NodeA", "NodeB"}
    for population, (node_ids, data) in report.populations.items():
        assert node_ids == list(range(3 if population == "NodeA" else 2))
        assert data.shape == (50, len(node_ids))
        assert np.isfinite(data.to_numpy()).all()
