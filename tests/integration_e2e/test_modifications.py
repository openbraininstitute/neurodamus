"""Experimental manipulations selected entirely through SONATA configuration."""

import numpy as np
import pytest

from tests.conftest import RINGTEST_DIR
from tests.utils import ReportReader


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, expected",
    [pytest.param(
        {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
            "run": {"tstop": 5},
            "conditions": {"modifications": [modification]},
            "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
            "reports": {"modified": {
                **({"type": "compartment", "cells": "RingA", "sections": "soma"}
                   if not report else report),
                "variable_name": variable, "dt": 0.1, "start_time": 0,
                "end_time": 5,
            }},
        }}, expected, id=f"{modification['type']}-{modification['name']}",
    ) for modification, variable, expected, report in [
        ({"name": "block", "type": "ttx", "node_set": "RingA"},
         "ttxo_level_TTXDynamicsSwitch", 1, {}),
        ({"name": "capacitance", "type": "configure_all_sections", "node_set": "RingA",
          "section_configure": "%s.cm *= 2; %s.gnabar_hh = 0"}, "cm", 2, {}),
        ({"name": "missing", "type": "configure_all_sections", "node_set": "RingA",
          "section_configure": "%s.nonexistent_attribute = 2"}, "cm", 1, {}),
        ({"name": "out_of_bounds", "type": "section", "node_set": "RingA",
          "section_configure": "soma[99].cm = 2"}, "cm", 1, {}),
        ({"name": "soma", "type": "section", "node_set": "RingA",
          "section_configure": "soma[0].gnabar_hh = 0"}, "gnabar_hh", 0, {}),
        ({"name": "negative", "type": "section", "node_set": "RingA",
          "section_configure": "soma[0].e_pas = -70"}, "e_pas", -70, {}),
        ({"name": "missing", "type": "section", "node_set": "RingA",
          "section_configure": "soma[0].cm = 2; soma[0].nonexistent_attribute = 2"},
         "cm", 1, {}),
        ({"name": "missing", "type": "section_list", "node_set": "RingA",
          "section_configure": "somatic.cm = 2; somatic.nonexistent_attribute = 2"},
         "cm", 1, {}),
        ({"name": "somatic", "type": "section_list", "node_set": "RingA",
          "section_configure": "somatic.gnabar_hh *= 2; somatic.gnabar_hh /= 4"},
         "gnabar_hh", 0.06, {}),
        ({"name": "missing", "type": "compartment_set", "compartment_set": "csA",
          "section_configure": "cm = 2; nonexistent_attribute = 2"}, "cm", 1,
         {"type": "compartment_set", "compartment_set": "csA"}),
        ({"name": "selected", "type": "compartment_set", "compartment_set": "csA",
          "section_configure": "cm -= -1"}, "cm", 2,
         {"type": "compartment_set", "compartment_set": "csA"}),
    ]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_configured_modification_report(
    create_tmp_simulation_config_file, expected, tmp_path, run_neurodamus,
):
    run_neurodamus(create_tmp_simulation_config_file)
    report = ReportReader(tmp_path / "output/modified.h5")
    assert report.populations
    for _, data in report.populations.values():
        assert data.size
        np.testing.assert_allclose(data.to_numpy(), expected)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, message",
    [pytest.param(
        {"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
            "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
            "conditions": {"modifications": [{
                "name": "invalid", "type": modification_type,
                **({"compartment_set": "csA"} if modification_type == "compartment_set"
                   else {"node_set": "RingA"}),
                "section_configure": expression,
            }]},
        }}, message, id=name,
    ) for name, modification_type, expression, message in [
        ("section-expression", "section", "soma[0].cm", "must contain assignments only"),
        ("section-bare-target", "section", "cm = 2", "must use syntax"),
        ("section-invalid-owner", "section", "cell.soma[0].cm = 2", "Invalid syntax for section type"),
        ("unknown-section", "section", "unknown[0].cm = 2", "Unknown section type"),
        ("list-bare-target", "section_list", "cm = 2", "must use syntax"),
        ("list-invalid-owner", "section_list", "somatic.soma.cm = 2", "Invalid syntax for section type"),
        ("unknown-list", "section_list", "unknown.cm = 2", "Unknown section list"),
        ("compartment-qualified-target", "compartment_set", "soma.cm = 2", "must target variables"),
        ("bare-assignment", "configure_all_sections", "cm = 2", "single assignments"),
        ("expression", "configure_all_sections", "%s.cm", "semicolon-separated assignments"),
        ("chained-assignment", "configure_all_sections", "%s.cm = cm = 2", "single assignments"),
        ("unindexed-section", "section", "soma.gnabar_hh = 0", "Section must be indexed"),
        ("nonconstant-index", "section", "soma[a].gnabar_hh = 0", "Section index must be constant"),
        ("mixed-sections", "section", "soma[0].cm = 2; dend[0].cm = 2", "same section"),
        ("mixed-section-lists", "section_list", "somatic.cm = 2; basal.cm = 2", "same section type"),
        ("nonnumeric-value", "section", "soma[0].cm = other", "Only numeric constants"),
        ("unsupported-operator", "section", "soma[0].cm **= 2", "Unsupported operator"),
        ("multiple-targets", "section", "soma[0].cm = soma[0].Ra = 2", "single-target assignments"),
    ]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_invalid_modification_config(create_tmp_simulation_config_file, message, run_neurodamus):
    result = run_neurodamus(create_tmp_simulation_config_file, check=False)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
