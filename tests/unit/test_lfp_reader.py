import h5py
import numpy as np
import numpy.testing as npt
import pytest

from ..conftest import RINGTEST_DIR
from neurodamus.core.configuration import ConfigurationError, open_electrodes_file
from neurodamus.core.coreneuron_configuration import CompartmentMapping

LFP_FILE = RINGTEST_DIR / "lfp_file.h5"


def test_open_electrodes_file(tmp_path):
    populations = open_electrodes_file(str(LFP_FILE))
    assert sorted(populations) == ["RingA", "RingB"]
    assert populations["RingA"].number_of_electrodes == 2
    assert populations["RingB"].number_of_electrodes == 3

    with pytest.raises(ConfigurationError, match="Cannot read the LFP electrodes file"):
        open_electrodes_file("invalid_file.h5")

    not_hdf5 = tmp_path / "text.h5"
    not_hdf5.write_text("text")
    with pytest.raises(ConfigurationError, match="Cannot read the LFP electrodes file"):
        open_electrodes_file(str(not_hdf5))

    # another SONATA file
    with pytest.raises(ConfigurationError, match="has no valid population"):
        open_electrodes_file(str(RINGTEST_DIR / "nodes_A.h5"))

    no_factors = tmp_path / "no_factors.h5"
    with h5py.File(no_factors, "w") as h5:
        h5.create_group("electrodes/RingA")
        h5["RingA/node_ids"] = [0]
        h5["RingA/offsets"] = [0, 2]
    with pytest.raises(ConfigurationError, match="Cannot read the LFP electrodes file"):
        open_electrodes_file(str(no_factors))


def test_get_lfp_factors(caplog):
    """
    Test that _get_lfp_factors correctly extracts the scaling factors
    as a 2D numpy array (n_compartments, n_electrodes).
    """
    populations = open_electrodes_file(str(LFP_FILE))

    # Test with valid inputs for both populations
    matrix = CompartmentMapping._get_lfp_factors(populations, 2, ("RingA", 0))
    assert matrix is not None
    assert matrix.shape == (5, 2)  # 5 compartments, 2 electrodes
    expected_flat = np.array(
        [0.111, 0.112, 0.121, 0.122, 0.131, 0.132, 0.141, 0.142, 0.151, 0.152]
    )
    npt.assert_allclose(matrix.flatten(), expected_flat)

    matrix = CompartmentMapping._get_lfp_factors(populations, 1001, ("RingB", 1000))
    assert matrix is not None
    assert matrix.shape == (5, 3)  # 5 compartments, 3 electrodes
    expected_flat = np.array([
        0.064, 0.065, 0.066, 0.074, 0.075, 0.076, 0.084, 0.085, 0.086,
        0.094, 0.095, 0.096, 0.104, 0.105, 0.106
    ])
    npt.assert_allclose(matrix.flatten(), expected_flat)
    assert "not found in the electrodes file" not in caplog.text

    # Test with invalid inputs — returns None
    for gid, pop_info in ((3, ("RingA", 0)), (0, ("WrongPop", 0)), (0, ("RingA", 10))):
        caplog.clear()
        assert CompartmentMapping._get_lfp_factors(populations, gid, pop_info) is None
        assert "not found in the electrodes file" in caplog.text


def test_interleave_lfp_factors():
    """Test that _interleave_lfp_factors correctly interleaves per-report matrices."""
    file_A = open_electrodes_file(str(RINGTEST_DIR / "lfp_3elec_ringA.h5"))
    file_B = open_electrodes_file(str(RINGTEST_DIR / "lfp_2elec_ringA_cell0.h5"))

    # gid 0 is in both files
    pop_info = ("RingA", 0)
    all_factors, offsets = CompartmentMapping._interleave_lfp_factors(
        [file_A, file_B], 0, pop_info
    )

    # offsets: [0, 3, 5] — report A has 3 electrodes, report B has 2
    assert offsets == [0, 3, 5]

    # Verify interleaving: for each compartment, A's 3 values then B's 2 values
    matrix_A = CompartmentMapping._get_lfp_factors(file_A, 0, pop_info)
    matrix_B = CompartmentMapping._get_lfp_factors(file_B, 0, pop_info)
    expected = np.hstack([matrix_A, matrix_B]).flatten()
    npt.assert_allclose(np.array(all_factors.to_python()), expected)

    # gid 1 is only in A, not in B
    all_factors, offsets = CompartmentMapping._interleave_lfp_factors(
        [file_A, file_B], 1, pop_info
    )
    assert offsets == [0, 3, 3]  # B contributes 0 electrodes
    expected_A_only = CompartmentMapping._get_lfp_factors(file_A, 1, pop_info).flatten()
    npt.assert_allclose(np.array(all_factors.to_python()), expected_A_only)
