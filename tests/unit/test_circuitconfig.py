"""Tests for typed population settings and their SONATA loading path."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest

from tests.conftest import RINGTEST_DIR

from neurodamus.core.configuration import ConfigurationError, _validate_circuits
from neurodamus.io.population_config import (
    EdgePopulationConfig,
    NodePopulationConfig,
    PopulationLocation,
    PopulationTarget,
)
from neurodamus.io.sonata_config import load_simulation_config
from neurodamus.ngv import GlioVascularManager


@pytest.mark.parametrize(
    "create_tmp_simulation_config",
    [{"simconfig_fixture": "ringtest_baseconfig"}],
    indirect=True,
)
def test_ringtest_population_config(create_tmp_simulation_config):
    config = load_simulation_config(create_tmp_simulation_config).circuits["RingA"]
    assert config.location == PopulationLocation(str(RINGTEST_DIR / "nodes_A.h5"), "RingA")
    assert config.name == "RingA"
    assert config.target == PopulationTarget("Mosaic", "RingA")
    assert config.models_dir == str(RINGTEST_DIR / "hoc")
    assert config.morphologies_dir == str(RINGTEST_DIR / "morphologies/asc")
    assert config.morphology_format == "asc"
    assert config.population_type == "biophysical"
    edge = config.inner_edge
    assert edge.location == PopulationLocation(
        str(RINGTEST_DIR / "local_edges_A.h5"), "RingA__RingA__chemical"
    )
    assert edge.source == edge.file_source == "RingA"
    assert edge.destination == edge.file_target == "RingA"


def test_empty_population():
    config = NodePopulationConfig.empty()
    assert config.location is None
    assert config.nodes_file is None
    assert config.name is None
    assert config.inner_edge is None
    assert config.morphologies_dir is None


def test_target_changes_do_not_change_file_identity():
    config = NodePopulationConfig(
        location=PopulationLocation("nodes.h5", "A"), target=PopulationTarget("All", "A")
    )
    with pytest.raises(FrozenInstanceError):
        config.target.nodeset_name = "cycle1"
    updated = replace(config, target=PopulationTarget("cycle1", "runtime_alias"))
    assert updated.name == config.name
    assert updated.location is config.location
    assert config.target == PopulationTarget("All", "A")
    assert config.name == "A"
    assert config.location.population == "A"
    with pytest.raises(FrozenInstanceError):
        config.location.population = "other"
    assert NodePopulationConfig.empty().target is not NodePopulationConfig.empty().target


def test_no_legacy_morphology_fallback():
    config = NodePopulationConfig(
        location=PopulationLocation("nodes.h5", "A"), morphologies_dir="morphologies"
    )
    _validate_circuits(SimpleNamespace(settings=SimpleNamespace(circuits={"A": config})))
    assert config.morphologies_dir == "morphologies"
    assert config.morphology_format is None


@pytest.mark.parametrize("nodes_file,edges_file", [
    ("nodes.sonata", "edges.h5"), ("nodes.h5", "edges.sonata")
])
def test_validate_file_extension(nodes_file, edges_file):
    config = NodePopulationConfig(
        location=PopulationLocation(nodes_file, "A"),
        inner_edge=EdgePopulationConfig(
            PopulationLocation(edges_file, "edges"), "A", "A", "Synaptic", "A", "A"
        ),
    )
    with pytest.raises(ConfigurationError, match=r"\*.sonata files are no longer supported"):
        _validate_circuits(SimpleNamespace(settings=SimpleNamespace(circuits={"A": config})))


def test_cached_gliovascular_configuration():
    manager = object.__new__(GlioVascularManager)
    manager.circuit_conf = SimpleNamespace(vasculature_path="vasculature.h5")
    manager.validate_configuration(SimpleNamespace(vasculature_path="vasculature.h5"))
    with pytest.raises(ConfigurationError, match="same vasculature file"):
        manager.validate_configuration(SimpleNamespace(vasculature_path="other.h5"))
