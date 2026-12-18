"""Synapse models shipped with the circuit: the edges name them in model_template.

Reference:
https://sonata-extension.readthedocs.io/en/latest/synapse_helpers.html
"""

import json
import shutil

import h5py
import numpy as np
import pytest

from tests import utils
from tests.conftest import RINGTEST_DIR

from neurodamus import Neurodamus, synapse_models
from neurodamus.core import NeuronWrapper as Nd
from neurodamus.core.configuration import ConfigurationError

# A model on NEURON's Exp2Syn, reading its time constants and reversal potential
RING_EXP2_HELPER = """
strdef RingExp2Helper_NeededAttributes
RingExp2Helper_NeededAttributes = "rise_time;decay_time_2;reversal_potential"

begintemplate RingExp2Helper
objref synapse
public synapse
proc init() { localobj synParams
    synParams = $o2
    synapse = new Exp2Syn($3)
    synapse.tau1 = synParams.rise_time
    synapse.tau2 = synParams.decay_time_2
    synapse.e = synParams.reversal_potential
}
endtemplate RingExp2Helper
"""

# A model on ProbAMPANMDA_EMS, which applies the conductance ratio itself
RING_AMPANMDA_HELPER = """
{load_file("RNGSettings.hoc")}

begintemplate RingAMPANMDAHelper
objref synapse
public synapse
proc init() { local seed2  localobj synParams, rngInfo
    synParams = $o2
    synapse = new ProbAMPANMDA_EMS($3)
    synapse.tau_d_AMPA = synParams.DTC
    synapse.Use = abs(synParams.U)
    synapse.Dep = abs(synParams.D)
    synapse.Fac = abs(synParams.F)
    synapse.NMDA_ratio = 0.123
    rngInfo = new RNGSettings()
    seed2 = $6 * 65536 + $7 + rngInfo.getSynapseSeed() + 300
    synapse.setRNG($1 + 250, $4 + 100, seed2)
    synapse.synapseID = $4
}
endtemplate RingAMPANMDAHelper
"""

RING_A_EDGES = (("RingA", 0, "RingA", 1), ("RingA", 1, "RingA", 2), ("RingA", 2, "RingA", 0))
DYNAMICS = {
    "rise_time": [0.2, 0.3, 0.4],
    "decay_time_2": [2.0, 3.0, 4.0],
    "reversal_potential": [-70.0, 0.0, 0.0],
}
TM_ATTRIBUTES = ("u_syn", "depression_time", "facilitation_time", "decay_time", "n_rrp_vesicles")


def _write_models(ring_dir, library, model_template, dynamics=DYNAMICS, drop=()):
    """Name the models of the RingA -> RingA edges, and ship their helpers in models_dir"""
    models_dir = ring_dir / "synapse_models"
    models_dir.mkdir(exist_ok=True)
    (models_dir / "RingExp2Helper.hoc").write_text(RING_EXP2_HELPER)
    (models_dir / "RingAMPANMDAHelper.hoc").write_text(RING_AMPANMDA_HELPER)

    with h5py.File(ring_dir / "local_edges_A.h5", "r+") as edges_file:
        group = edges_file["edges/RingA__RingA__chemical/0"]
        group["model_template"] = np.array(model_template, dtype=np.uint32)
        group.create_dataset("@library/model_template", data=library, dtype=h5py.string_dtype())
        for name, values in dynamics.items():
            group[f"dynamics_params/{name}"] = np.array(values, dtype=np.float32)
        for name in drop:
            del group[name]

    config_path = ring_dir / "circuit_config.json"
    config = json.loads(config_path.read_text())
    edges = config["networks"]["edges"][0]["populations"]["RingA__RingA__chemical"]
    edges["models_dir"] = str(models_dir)
    config_path.write_text(json.dumps(config))


@pytest.fixture
def models_ringtest_dir(tmp_path):
    return shutil.copytree(RINGTEST_DIR, tmp_path / "ringtest")


def _simulation(ring_dir, tmp_path, *overrides):
    config = {
        "network": str(ring_dir / "circuit_config.json"),
        "node_sets_file": str(ring_dir / "nodesets.json"),
        "target_simulator": "NEURON",
        "run": {"random_seed": 1122, "dt": 0.1, "tstop": 10},
        "node_set": "Mosaic",
        "conditions": {"celsius": 35, "v_init": -65},
        "connection_overrides": list(overrides),
    }
    config_file = tmp_path / "simulation_config.json"
    config_file.write_text(json.dumps(config))
    return Neurodamus(str(config_file), disable_reports=True)


def _synapses(nd, edge):
    """The synapse of an edge, and its helper"""
    src_gid, tgt_gid, _, _ = utils.get_edge_data(nd, *edge)
    nclist = Nd.cvode.netconlist(nd._pc.gid2cell(src_gid), nd._pc.gid2cell(tgt_gid), "")
    assert len(nclist) == 1, edge
    synapse = nclist[0].syn()
    cell_ref = nd._pc.gid2cell(tgt_gid)
    helper = next(h for h in cell_ref.synHelperList if h.synapse == synapse)
    return synapse, helper.hname().split("[")[0]


def test_edges_name_their_models(models_ringtest_dir, tmp_path):
    """One population mixes two circuit models and a default one, whatever the syn_type_id"""
    _write_models(models_ringtest_dir, ["", "hoc:RingExp2", "hoc:RingAMPANMDA"], [1, 2, 0])
    nd = _simulation(models_ringtest_dir, tmp_path)

    exp2, helper = _synapses(nd, RING_A_EDGES[0])  # syn_type_id 60: inhibitory by default
    assert helper == "RingExp2Helper"
    assert exp2.hname().startswith("Exp2Syn[")
    assert (exp2.tau1, exp2.tau2, exp2.e) == pytest.approx((0.2, 2.0, -70.0))

    ampanmda, helper = _synapses(nd, RING_A_EDGES[1])
    assert helper == "RingAMPANMDAHelper"
    assert ampanmda.hname().startswith("ProbAMPANMDA_EMS[")
    assert ampanmda.tau_d_AMPA == pytest.approx(13.0)  # decay_time of the edge
    assert ampanmda.NMDA_ratio == pytest.approx(0.123)  # not overwritten by the simulator

    default, helper = _synapses(nd, RING_A_EDGES[2])  # syn_type_id 77: inhibitory
    assert helper == "GABAABHelper"
    assert default.tau_d_GABAA == pytest.approx(14.0)

    nd.run()  # The models simulate


def test_modoverride_takes_precedence(models_ringtest_dir, tmp_path):
    _write_models(models_ringtest_dir, ["", "hoc:RingExp2", "hoc:RingAMPANMDA"], [1, 2, 0])
    nd = _simulation(
        models_ringtest_dir,
        tmp_path,
        {
            "name": "A0->A",
            "source": "RingA_Cell0",
            "target": "RingA",
            "modoverride": "GABAAB",
        },
    )
    assert _synapses(nd, RING_A_EDGES[0])[1] == "GABAABHelper"
    assert _synapses(nd, RING_A_EDGES[1])[1] == "RingAMPANMDAHelper"


def test_modoverride_finds_circuit_helpers(models_ringtest_dir, tmp_path):
    """A modoverride can name a helper of models_dir, on edges without model_template"""
    _write_models(models_ringtest_dir, ["", "hoc:RingAMPANMDA"], [0, 0, 0])
    nd = _simulation(
        models_ringtest_dir,
        tmp_path,
        {
            "name": "A->A",
            "source": "RingA",
            "target": "RingA",
            "modoverride": "RingExp2",
        },
    )
    for edge in RING_A_EDGES:
        assert _synapses(nd, edge)[1] == "RingExp2Helper"


def test_tm_fields_optional_when_every_edge_names_a_model(models_ringtest_dir, tmp_path):
    _write_models(models_ringtest_dir, ["hoc:RingExp2"], [0, 0, 0], drop=TM_ATTRIBUTES)
    nd = _simulation(models_ringtest_dir, tmp_path)
    for edge, tau1 in zip(RING_A_EDGES, DYNAMICS["rise_time"], strict=True):
        synapse, helper = _synapses(nd, edge)
        assert helper == "RingExp2Helper"
        assert synapse.tau1 == pytest.approx(tau1)


@pytest.mark.parametrize(
    ("library", "model_template", "options", "error"),
    [
        pytest.param(["", "hoc:Missing"], [1, 0, 0], {}, "Missing.*has no helper", id="no helper"),
        pytest.param(
            ["", "hoc:GABAAB"],
            [1, 0, 0],
            {},
            "name of a simulator helper",
            id="simulator helper name",
        ),
        pytest.param(
            ["", "json:RingExp2"],
            [1, 0, 0],
            {},
            "Unsupported synapse model_template",
            id="unknown kind",
        ),
        pytest.param(
            ["", "hoc:RingExp2"],
            [1, 0, 0],
            {"dynamics": {"rise_time": [0.2] * 3}},
            "has no decay_time_2 in dynamics_params or /0",
            id="missing attribute",
        ),
        pytest.param(
            ["", "hoc:RingExp2"],
            [1, 0, 0],
            {"drop": TM_ATTRIBUTES},
            "every edge must name a synapse model",
            id="no TM fields for default edges",
        ),
    ],
)
def test_invalid_models(models_ringtest_dir, tmp_path, library, model_template, options, error):
    _write_models(models_ringtest_dir, library, model_template, **options)
    with pytest.raises(ConfigurationError, match=error):
        _simulation(models_ringtest_dir, tmp_path)


def _helper_dirs(tmp_path, *contents):
    """A models_dir per contents, each with a RingExp2Helper.hoc of those contents"""
    dirs = [tmp_path / f"models{i}" for i in range(len(contents))]
    for models_dir, text in zip(dirs, contents, strict=True):
        models_dir.mkdir()
        (models_dir / "RingExp2Helper.hoc").write_text(text)
    return dirs


@pytest.mark.forked
def test_populations_can_ship_copies_of_a_helper(tmp_path):
    first, copy = _helper_dirs(tmp_path, RING_EXP2_HELPER, RING_EXP2_HELPER)
    model_id = synapse_models.register_model("hoc:RingExp2", first)
    assert synapse_models.register_model("hoc:RingExp2", copy) == model_id


@pytest.mark.forked
def test_a_helper_name_has_one_definition(tmp_path):
    first, other = _helper_dirs(tmp_path, RING_EXP2_HELPER, RING_EXP2_HELPER + "// changed\n")
    synapse_models.load_helper("RingExp2", first, from_simulator=False)
    with pytest.raises(
        ConfigurationError, match=r"models1/RingExp2Helper\.hoc defines it differently"
    ):
        synapse_models.load_helper("RingExp2", other, from_simulator=False)


@pytest.mark.forked
@pytest.mark.parametrize("name", ["../RingExp2", "sub/RingExp2", "Ring.Exp2", "1Ring", "Ring Exp2"])
def test_model_names_cannot_leave_models_dir(tmp_path, name):
    (models_dir,) = _helper_dirs(tmp_path, RING_EXP2_HELPER)
    (models_dir / "sub").mkdir()
    (models_dir / "sub" / "RingExp2Helper.hoc").write_text(RING_EXP2_HELPER)
    (tmp_path / "RingExp2Helper.hoc").write_text(RING_EXP2_HELPER)  # outside models_dir
    with pytest.raises(ConfigurationError, match="Invalid synapse model name"):
        synapse_models.register_model(f"hoc:{name}", models_dir)
    with pytest.raises(ConfigurationError, match="Invalid synapse model name"):
        synapse_models.load_override_helper(name)
