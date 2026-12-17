"""Synapse helpers: the HOC templates that create the synapses of chemical edges.

A helper ``<Name>Helper`` is defined in ``<Name>Helper.hoc``. It comes either from the
``models_dir`` of the edge population, for the synapse models a circuit ships and names in
``model_template`` (``hoc:<Name>``), or from the simulator, for its own models. See
https://sonata-extension.readthedocs.io/en/latest/synapse_helpers.html
"""

from pathlib import Path

from .core import NeuronWrapper as Nd
from .core.configuration import ConfigurationError

MODEL_TEMPLATE_PREFIX = "hoc:"
SIMULATOR_HELPERS = frozenset({"AMPANMDA", "GABAAB", "GluSynapse", "Exp2Syn"})
"""Names of the helpers the simulator ships. Circuit helpers can't reuse them."""

_SIMULATOR = "the simulator's HOC_LIBRARY_PATH"
_sources = {}  # helper name -> where it was loaded from
_model_names = []  # model id -> helper name, for the models named in model_template


def load_helper(name, models_dir, *, from_simulator):
    """Load the helper ``<name>Helper``, once, and return its template name.

    It is looked up in ``models_dir``, then, if ``from_simulator``, among the simulator's
    helpers. Template names are global in NEURON, so a name can be loaded from one place only.
    """
    path = Path(models_dir, f"{name}Helper.hoc") if models_dir else None
    if path is not None and path.is_file():
        if name in SIMULATOR_HELPERS:
            raise ConfigurationError(
                f"Synapse helper {path} uses the name of a simulator helper: {name}Helper"
            )
        source = str(path.resolve())
    elif from_simulator:
        source = _SIMULATOR
    else:
        raise ConfigurationError(
            f"Synapse model '{name}' has no helper: {name}Helper.hoc is not in the "
            f"models_dir of its edge population ({models_dir or 'not set'})"
        )

    loaded_from = _sources.get(name)
    if loaded_from is None:
        if source == _SIMULATOR:
            Nd.load_hoc(f"{name}Helper")
        elif not Nd.h.load_file(source):
            raise ConfigurationError(f"Can't load synapse helper {source}")
        _sources[name] = source
    elif loaded_from != source:
        raise ConfigurationError(
            f"Synapse helper {name}Helper is loaded from {loaded_from}, it can't be "
            f"loaded from {source} too"
        )
    return f"{name}Helper"


def load_override_helper(name):
    """Load the helper a modoverride names, unless loaded already, e.g. from a models_dir"""
    if not hasattr(Nd.h, f"{name}Helper"):
        load_helper(name, None, from_simulator=True)


def helper_attributes(helper):
    """The edge attributes a helper reads, and those to scale like U, from its globals"""

    def names(suffix):
        value = getattr(Nd.h, helper + suffix, None)
        return [name for name in value.split(";") if name] if value else []

    return names("_NeededAttributes"), names("_UHillScaleVariables")


def register_model(model_template, models_dir):
    """Load the helper of a ``model_template`` value and return its model id.

    The model id indexes the helpers of all the edge populations; -1 is the default model.
    """
    if not model_template:
        return -1
    if not model_template.startswith(MODEL_TEMPLATE_PREFIX):
        raise ConfigurationError(
            f"Unsupported synapse model_template '{model_template}': "
            f"expected '{MODEL_TEMPLATE_PREFIX}<Name>' or an empty string"
        )
    name = model_template.removeprefix(MODEL_TEMPLATE_PREFIX)
    if name in SIMULATOR_HELPERS:
        raise ConfigurationError(
            f"Synapse model_template '{model_template}' uses the name of a simulator helper"
        )
    load_helper(name, models_dir, from_simulator=False)
    if name not in _model_names:
        _model_names.append(name)
    return _model_names.index(name)


def model_helper(model_id):
    """The helper template of a model id from register_model"""
    return getattr(Nd.h, _model_names[model_id] + "Helper")


def model_name(model_id):
    return _model_names[model_id]
