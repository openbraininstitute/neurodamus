import copy
from pathlib import Path

import numpy as np
import pytest

from ..conftest import RINGTEST_DIR, V5_SONATA
from ..utils import ReportReader
from neurodamus import Neurodamus
from neurodamus.core.configuration import ConfigurationError, SimConfig
from neurodamus.core.coreneuron_simulation_config import CoreSimulationConfig
from neurodamus.utils.pyutils import CumulativeError

_BASE_EXTRA_CONFIG = {
    "simconfig_fixture": "TO_BE_REPLACED",
    "extra_config": {
        "target_simulator": "TO_BE_REPLACED",
        "inputs": {
            "override_field": 1,
            "Stimulus": {
                "module": "pulse",
                "input_type": "current_clamp",
                "represents_physical_electrode": True,
                "amp_start": 3,
                "width": 10,
                "frequency": 50,
                "delay": 0,
                "duration": 50,
                "node_set": "TO_BE_REPLACED",
                },
            },
        "reports": {
            "compartment_v": {
                "type": "compartment",
                "cells": "Mosaic",
                "variable_name": "v",
                "sections": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none"
                },
            "summation_v": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "v",
                "sections": "soma",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "compartment_i_membrane": {
                "type": "compartment",
                "cells": "Mosaic",
                "variable_name": "i_membrane",
                "sections": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                },
            "summation_i_membrane": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "i_membrane",
                "sections": "soma",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "compartment_pas": {
                "type": "compartment",
                "cells": "Mosaic",
                "variable_name": "pas",
                "sections": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                },
            "summation_pas": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "pas",
                "sections": "soma",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "summation_v_area_scaling": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "v",
                "sections": "soma",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                },
            "summation_IClamp": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "IClamp",
                "sections": "all",
                "compartments": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "summation_i_membrane_IClamp": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "i_membrane,IClamp",
                "sections": "all",
                "compartments": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "summation_IClamp_i_membrane": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "IClamp,i_membrane",
                "sections": "all",
                "compartments": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            "summation_ProbAMPANMDA_EMS": {
                "type": "summation",
                "cells": "Mosaic",
                "variable_name": "ProbAMPANMDA_EMS",
                "sections": "all",
                "compartments": "all",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
                "scaling": "none",
                },
            },
            },
        }


def make_extra_config(base, simulator):
    assert base in ["v5_sonata_config", "ringtest_baseconfig"], f"Unsupported base config: {base}"

    ans = copy.deepcopy(_BASE_EXTRA_CONFIG)
    ans["extra_config"]["target_simulator"] = simulator
    ans["simconfig_fixture"] = base

    if base == "v5_sonata_config":
        ans["extra_config"]["inputs"]["Stimulus"]["node_set"] = "Mini5"
        ans["extra_config"]["compartment_sets_file"] = str(V5_SONATA / "compartment_sets.json")
        ans["extra_config"]["reports"]["compartment_set_v"] = {
            "type": "compartment_set",
            "compartment_set": "cs1",
            "variable_name": "v",
            "dt": 1,
            "start_time": 0.0,
            "end_time": 40.0,
            "scaling": "none"
        }
        ans["extra_config"]["reports"]["compartment_set_i_membrane"] = {
            "type": "compartment_set",
            "compartment_set": "cs1",
            "variable_name": "i_membrane",
            "dt": 1,
            "start_time": 0.0,
            "end_time": 40.0,
            "scaling": "none"
        }
        ans["extra_config"]["reports"]["compartment_set_pas"] = {
            "type": "compartment_set",
            "compartment_set": "cs1",
            "variable_name": "pas",
            "dt": 1,
            "start_time": 0.0,
            "end_time": 40.0,
            "scaling": "none"
        }
        ans["extra_config"]["reports"]["synapse_ProbAMPANMDA_EMS_tau_d_AMPA"] = {
                "type": "synapse",
                "cells": "Mosaic",
                "variable_name": "ProbAMPANMDA_EMS.tau_d_AMPA",
                "sections": "all",
                "unit": "nS",
                "dt": 1,
                "start_time": 0.0,
                "end_time": 40.0,
        }
    else:
        ans["extra_config"]["inputs"]["Stimulus"]["node_set"] = "RingA"
        ans["extra_config"]["compartment_sets_file"] = str(RINGTEST_DIR / "compartment_sets.json")
        ans["extra_config"]["reports"]["compartment_set_A_v"] = {
            "type": "compartment_set",
            "compartment_set": "csA",
            "variable_name": "v",
            "dt": 1,
            "start_time": 0.0,
            "end_time": 40.0,
            "scaling": "none"
        }
        ans["extra_config"]["reports"]["compartment_set_B_v"] = {
            "type": "compartment_set",
            "compartment_set": "csB",
            "variable_name": "v",
            "dt": 1,
            "start_time": 0.0,
            "end_time": 40.0,
            "scaling": "none"
        }

    return ans


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        make_extra_config("v5_sonata_config", "NEURON"),
        make_extra_config("v5_sonata_config", "CORENEURON"),
        make_extra_config("ringtest_baseconfig", "NEURON"),
        make_extra_config("ringtest_baseconfig", "CORENEURON"),
    ],
    indirect=True,
)
@pytest.mark.slow
def test_reports_compartment_vs_summation_reference_compartment_set(create_tmp_simulation_config_file):
    """
    Test that the summation report matches the summed compartment report.

    Runs a simulation generating both compartment and summation reports for 'pas',
    then asserts that summing compartment data per gid equals the summation report data,
    within numerical tolerance.
    """
    nd = Neurodamus(create_tmp_simulation_config_file)
    output_dir = Path(SimConfig.settings.run.output_root)
    is_v5_sonata = "output_sonata2" in str(output_dir)
    reference_dir = V5_SONATA / "reference" / "reports" if is_v5_sonata else RINGTEST_DIR / "reference" / "reports"

    nd.run()
    loose_tols = {"rtol": 1e-6, "atol": 1e-6}

    # compartment vs summation
    for var in ["v", "i_membrane", "pas"]:
        r_compartment = ReportReader(output_dir / f"compartment_{var}.h5")
        r_summation = ReportReader(output_dir / f"summation_{var}.h5")

        r_compartment.convert_to_summation()
        # summation after report printing loses accuracy due to truncation
        # We use the loose tols in that case
        assert r_compartment.allclose(r_summation, **loose_tols), f"The summation-converted-compartment:\n{r_compartment}\ndiffers from the summation one:\n{r_summation}"

    # summation vs summation. Variable reordering
    r_summation_i_membrane_IClamp = ReportReader(output_dir / f"summation_i_membrane_IClamp.h5")
    r_summation_IClamp_i_membrane = ReportReader(output_dir / f"summation_IClamp_i_membrane.h5")
    assert r_summation_i_membrane_IClamp == r_summation_IClamp_i_membrane, (
        "Reports from 'summation_i_membrane_IClamp.h5' and 'summation_IClamp_i_membrane.h5' differ."
    )

    # summation vs manual sum
    r_summation_IClamp = ReportReader(output_dir / f"summation_IClamp.h5")
    r_compartment_i_membrane = ReportReader(output_dir / f"compartment_i_membrane.h5")
    r_summation_i_membrane_IClamp_manual = r_compartment_i_membrane+ r_summation_IClamp
    # summation after report printing loses accuracy due to truncation
    # We use the loose tols in that case
    assert r_summation_i_membrane_IClamp.allclose(r_summation_i_membrane_IClamp_manual, **loose_tols), "Summation report does not match manual addition of compartment_i_membrane and summation_IClamp reports."

    # Compare files to reference. Since the reference is fixed, this is also a comparison neuron vs coreneuron
    # reference produced with neuron
    # coreneuron does not have exactly the same results, we use the loose tols in that case
    loose_tol_files = {"summation_i_membrane.h5"}
    for ref_file in reference_dir.glob("*.h5"):
        r_reference = ReportReader(ref_file)
        file = output_dir / ref_file.name
        r = ReportReader(file)

        assert r.allclose(r_reference, **(loose_tols if ref_file.name in loose_tol_files else {})), f"The reports differ:\n{file}\n{ref_file}"

    # compartment vs compartment_set
    # magic list of positions in the full compartment list. It was done by hand because there isn't a clear cut way
    # to associate columns among compartment and compartment_sets. In particular there is no compartment_id in the
    # reports (nor offset)
    if is_v5_sonata:
        ids = [0, 7, 7, 8, 190, 206, 348, 360]
        for var in ["v", "i_membrane", "pas"]:
            r_compartment = ReportReader(output_dir / f"compartment_{var}.h5")
            r_compartment = r_compartment.reduce_to_compartment_set_report("default", ids)
            r_compartment_set = ReportReader(output_dir / f"compartment_set_{var}.h5")

            assert r_compartment == r_compartment_set, f"Compartment and compartment_set reports differ for var: `{var}`\n{r_compartment}\r{r_compartment_set}"
    else:
        r_compartment = ReportReader(output_dir / "compartment_v.h5")
        r_compartment_A = r_compartment.reduce_to_compartment_set_report("RingA", [5, 8, 9])
        r_compartment_set_A = ReportReader(output_dir / "compartment_set_A_v.h5")
        assert r_compartment_A == r_compartment_set_A
        r_compartment_B = r_compartment.reduce_to_compartment_set_report("RingB", [0, 1, 2])
        r_compartment_set_B = ReportReader(output_dir / "compartment_set_B_v.h5")
        assert r_compartment_B == r_compartment_set_B


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        {
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "target_simulator": "NEURON",
                "reports": {
                    "compartment_IClamp": {
                        "type": "compartment",
                        "cells": "Mosaic",
                        "variable_name": "IClamp",
                        "sections": "all",
                        "compartments": "all",
                        "dt": 1,
                        "start_time": 0.0,
                        "end_time": 40.0,
                        "scaling": "none",
                        },
                    },
                },
            }
        ],
    indirect=True,
    )
@pytest.mark.slow
def test_compartment_missing_iclamp_ref(create_tmp_simulation_config_file):
    """
    Compartment reports should raise an error when requesting a reference value
    that is not present in all compartments.
    """
    with pytest.raises(CumulativeError, match="No reference found for variable 'i' of mechanism 'IClamp' at location 0.5"):
        Neurodamus(create_tmp_simulation_config_file)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
{
            "simconfig_fixture": "v5_sonata_config",
            "extra_config": {
                "target_simulator": "NEURON",
                "reports": {
                    "compartment_ProbAMPANMDA_EMS": {
                        "type": "compartment",
                        "cells": "Mosaic",
                        "variable_name": "ProbAMPANMDA_EMS",
                        "sections": "all",
                        "compartments": "all",
                        "dt": 1,
                        "start_time": 0.0,
                        "end_time": 40.0,
                        "scaling": "none",
                    },
                },
            },
        }
    ],
    indirect=True,
)
@pytest.mark.slow
def test_compartment_missing_ref(create_tmp_simulation_config_file):
    """
    Compartment reports should raise an error when requesting a reference value
    that is not present in all compartments.
    """
    with pytest.raises(CumulativeError, match="Expected one reference for variable 'i' of mechanism 'ProbAMPANMDA_EMS' at location 0.5, but found 8"):
        Neurodamus(create_tmp_simulation_config_file)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
{
            "simconfig_fixture": "ringtest_baseconfig",
            "extra_config": {
                "target_simulator": "NEURON",
                "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
                "inputs": {
                    "override_field": 1,
                    "Stimulus": {
                        "module": "pulse",
                        "input_type": "current_clamp",
                        "represents_physical_electrode": True,
                        "amp_start": 3,
                        "width": 10,
                        "frequency": 50,
                        "delay": 0,
                        "duration": 50,
                        "node_set": "RingA",
                    },
                },
                "reports": {
                    "compartment_set_A_v": {
                        "type": "compartment_set",
                        "compartment_set": "csA",
                        "variable_name": "v",
                        "dt": 1,
                        "start_time": 0.0,
                        "end_time": 40.0,
                        "scaling": "none"
                    }
                },
            },
        }

    ],
    indirect=True,
)
@pytest.mark.slow
def test_results_are_identical_with_single_report(create_tmp_simulation_config_file):
    """
    Test that a compartment set report can be retrieved and processed
    when no other reports are present.

    Neurodamus may cache `NodesetTarget` for reuse. Since compartment sets
    depend on the general `node_sets` keyword to resolve targets, this mechanism
    is fragile. Cached targets could mask the issue. This test ensures that
    the report works correctly without relying on cached targets.
    """
    nd = Neurodamus(create_tmp_simulation_config_file)
    output_dir = Path(SimConfig.settings.run.output_root)
    reference_dir = RINGTEST_DIR / "reference" / "reports"
    nd.run()

    # Compare files to reference
    file_name = "compartment_set_A_v.h5"
    r_reference = ReportReader(reference_dir / file_name)
    r = ReportReader(output_dir / file_name )
    assert r_reference == r


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [
        make_extra_config("v5_sonata_config", "CORENEURON"),
    ],
    indirect=True,
)
def test_reports_cell_permute(create_tmp_simulation_config_file):
    """
    Test that enabling cell permutation (cell_permute=node-adjacency) preserves report consistency.
    """
    nd = Neurodamus(create_tmp_simulation_config_file, cell_permute="node-adjacency", keep_build=True)
    output_dir = Path(SimConfig.settings.run.output_root)
    reference_dir = V5_SONATA / "reference" / "reports"
    sim_conf = CoreSimulationConfig.load("build/sim.conf")
    assert sim_conf.cell_permute == 1

    nd.run()
    loose_tols = {"rtol": 1e-6, "atol": 1e-6}

    # Compare files to reference. Since the reference is fixed, this is also a comparison neuron vs coreneuron
    # reference produced with neuron
    # coreneuron does not have exactly the same results, we use the loose tols in that case
    loose_tol_files = {"summation_i_membrane.h5"}
    for ref_file in reference_dir.glob("*.h5"):
        r_reference = ReportReader(ref_file)
        file = output_dir / ref_file.name
        r = ReportReader(file)

        assert r.allclose(r_reference, **(loose_tols if ref_file.name in loose_tol_files else {})), f"The reports differ:\n{file}\n{ref_file}"


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, reference",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "target_simulator": "CORENEURON", "run": {"tstop": 2},
        "inputs": {"pulse": {
            "module": "pulse", "input_type": "current_clamp", "node_set": "RingA",
            "delay": 1, "duration": 50, "represents_physical_electrode": True,
            "amp_start": 10, "width": 1, "frequency": 50,
        }},
        "reports": {
            **({"a_disabled": {
                "type": "lfp", "cells": "RingA", "enabled": False,
                "electrodes_file": str(RINGTEST_DIR / "lfp_3elec_ringA.h5"),
                "dt": 0.1, "start_time": 0, "end_time": 2,
            }} if disabled else {}),
            **{name: {
                "type": "lfp", "cells": cells, "method": method,
                "electrodes_file": str(RINGTEST_DIR / electrodes),
                "dt": 0.1, "start_time": 0, "end_time": 2,
            } for name, method in [("lfp", "by_cell"), ("lfp_sum", "sum")]},
        },
    }}, reference, id=f"{reference}-{'after-disabled' if disabled else 'single'}")
     for cells, electrodes, reference in [
         ("RingA", "lfp_3elec_ringA.h5", "lfp_single_A.h5"),
         ("RingA_Cell0", "lfp_2elec_ringA_cell0.h5", "lfp_single_B.h5"),
     ] for disabled in [False, True]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_lfp_configured_electrodes(create_tmp_simulation_config_file, reference, tmp_path):
    Neurodamus(create_tmp_simulation_config_file).run()
    actual = ReportReader(tmp_path / "output/lfp.h5")
    expected = ReportReader(RINGTEST_DIR / "reference/lfp_reports" / reference)
    assert actual.allclose(expected, rtol=1e-5, atol=1e-8)
    assert not (tmp_path / "output/a_disabled.h5").exists()
    summed = ReportReader(tmp_path / "output/lfp_sum.h5")
    assert set(summed.populations) == set(actual.populations)
    for population, (_, per_cell) in actual.populations.items():
        node_ids, total = summed.populations[population]
        assert node_ids == [0]
        expected_sum = per_cell.T.groupby(level=1).sum().T
        np.testing.assert_array_equal(total.index, per_cell.index)
        np.testing.assert_allclose(total.to_numpy(), expected_sum.to_numpy(), rtol=1e-5,
                                   atol=1e-6 * np.abs(per_cell.to_numpy()).max())


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, start, end",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "target_simulator": simulator, "run": {"tstop": 5},
        "reports": {"window": {
            "type": "compartment", "cells": "RingA", "sections": sections,
            "compartments": "all", "variable_name": "v", "dt": 0.1,
            "start_time": start, "end_time": end, "file_name": "chosen.h5",
        }},
    }}, start, min(end, 5), id=f"{simulator}-{sections}-{start}-{end}")
     for simulator in ["NEURON", "CORENEURON"]
     for sections, start, end in [("soma", 2, 4), ("soma", 0, 10), ("dend", 1, 3)]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_report_window(create_tmp_simulation_config_file, start, end, tmp_path):
    Neurodamus(create_tmp_simulation_config_file).run()
    report = ReportReader(tmp_path / "output/chosen.h5")
    node_ids, data = report.populations["RingA"]
    assert node_ids == [0, 1, 2] and data.size
    assert np.isfinite(data.to_numpy()).all()
    np.testing.assert_allclose(data.index, np.arange(start, end, 0.1), atol=1e-6)
    assert not (tmp_path / "output/window.h5").exists()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, message",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "run": {"tstop": 5}, "reports": {"invalid": {
            "type": "compartment", "cells": "RingA", "dt": 0.1,
            "start_time": 0, "end_time": 5,
            **({} if report.get("type") == "lfp" else {"sections": "soma", "variable_name": "v"}),
            **report,
        }},
    }}, message, id=name) for name, report, message in [
        ("lfp-wrong-backend", {"type": "lfp", "electrodes_file": str(RINGTEST_DIR / "lfp_file.h5")},
         "simulator is not set to CoreNEURON"),
        ("sampling-too-fast", {"dt": 0.05}, "smaller than simulation dt"),
        ("end-before-start", {"start_time": 4, "end_time": 2}, "before start time"),
        ("start-after-simulation", {"start_time": 6, "end_time": 8}, "before start time"),
    ]], indirect=["create_tmp_simulation_config_file"],
)
def test_invalid_report_config(create_tmp_simulation_config_file, message):
    with pytest.raises(CumulativeError, match=message):
        Neurodamus(create_tmp_simulation_config_file)


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "target_simulator": simulator, "run": {"tstop": 5},
        "compartment_sets_file": str(RINGTEST_DIR / "compartment_sets.json"),
        "reports": {
            "empty": {"type": "compartment_set", "compartment_set": "csA", "cells": "RingB",
                      "variable_name": "v", "dt": 0.1, "start_time": 0, "end_time": 5},
            "disabled": {"type": "compartment", "cells": "RingA", "sections": "soma",
                         "variable_name": "nonexistent", "dt": 0.01, "enabled": False,
                         "start_time": 6, "end_time": 8},
        },
    }}, id=simulator) for simulator in ["NEURON", "CORENEURON"]], indirect=True,
)
def test_empty_and_disabled_reports(create_tmp_simulation_config_file, tmp_path, capsys):
    Neurodamus(create_tmp_simulation_config_file).run()
    assert "matches none of the report's cells" in capsys.readouterr().out
    assert not (tmp_path / "output/disabled.h5").exists()
    # Neither simulator writes a file for a report with no points.
    assert not (tmp_path / "output/empty.h5").exists()


@pytest.mark.parametrize(
    "create_tmp_simulation_config_file, simulator, enabled",
    [pytest.param({"simconfig_fixture": "ringtest_baseconfig", "extra_config": {
        "target_simulator": simulator, "run": {"tstop": 5},
        "reports": {name: {"type": "compartment", "cells": "RingA", "sections": "soma",
            "variable_name": "v", "dt": 0.1, "start_time": 0, "end_time": 5,
            "enabled": active} for name, active in [("with space", True), ("with_space", enabled)]},
    }}, simulator, enabled, id=f"{simulator}-{'collision' if enabled else 'disabled'}")
     for simulator, enabled in [("NEURON", True), ("CORENEURON", True), ("CORENEURON", False)]],
    indirect=["create_tmp_simulation_config_file"],
)
def test_report_filename_collision(create_tmp_simulation_config_file, simulator, enabled, tmp_path):
    if simulator == "CORENEURON" and enabled:
        with pytest.raises(ConfigurationError, match="would both be written"):
            Neurodamus(create_tmp_simulation_config_file)
        return
    Neurodamus(create_tmp_simulation_config_file).run()
    filename = "with space.h5"  # CoreNEURON's normalized name is restored after the run.
    actual = ReportReader(tmp_path / "output" / filename)
    assert actual.populations
    if simulator == "NEURON":
        assert actual == ReportReader(tmp_path / "output/with_space.h5")
    else:
        assert not (tmp_path / "output/with_space.h5").exists()
