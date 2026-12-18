"""Synapse helpers: the HOC templates that create the synapses of chemical edges.

A helper ``<Name>Helper`` is defined in ``<Name>Helper.hoc``. It comes either from the
``models_dir`` of the edge population, for the synapse models a circuit ships and names in
``model_template`` (``hoc:<Name>``), or from the simulator, for its own models. See
https://sonata-extension.readthedocs.io/en/latest/synapse_helpers.html
"""

import re
from pathlib import Path

from .core import NeuronWrapper as Nd
from .core.configuration import ConfigurationError

MODEL_TEMPLATE_PREFIX = "hoc:"
SIMULATOR_HELPERS = frozenset({"AMPANMDA", "GABAAB", "GluSynapse", "Exp2Syn"})
"""Names of the helpers the simulator ships. Circuit helpers can't reuse them."""

# <Name>Helper is a HOC template name, so a valid <Name> can't hold a path out of models_dir
_VALID_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SIMULATOR = "the simulator's HOC_LIBRARY_PATH"

_loaded = {}  # helper name -> (source, file contents; None for the simulator's helpers)
_model_names = []  # model id -> helper name, for the models named in model_template


def load_helper(name, models_dir, *, from_simulator):
    """Load the helper ``<name>Helper``, once, and return its template name.

    It is looked up in ``models_dir``, then, if ``from_simulator``, among the simulator's
    helpers. Template names are global in NEURON: populations can ship the same helper
    only in files with the same contents.
    """
    if not _VALID_NAME.fullmatch(name):
        raise ConfigurationError(
            f"Invalid synapse model name '{name}': expected letters, digits and underscores"
        )
    path = Path(models_dir, f"{name}Helper.hoc") if models_dir else None
    if path is not None and path.is_file():
        if name in SIMULATOR_HELPERS:
            raise ConfigurationError(
                f"Synapse helper {path} uses the name of a simulator helper: {name}Helper"
            )
        source, contents = str(path), path.read_bytes()
    elif from_simulator:
        source, contents = _SIMULATOR, None
    else:
        raise ConfigurationError(
            f"Synapse model '{name}' has no helper: {name}Helper.hoc is not in the "
            f"models_dir of its edge population ({models_dir or 'not set'})"
        )

    if name in _loaded:
        loaded_source, loaded_contents = _loaded[name]
        if contents != loaded_contents:
            raise ConfigurationError(
                f"Synapse helper {name}Helper is loaded from {loaded_source}, "
                f"{source} defines it differently"
            )
        return f"{name}Helper"

    if contents is None:
        Nd.load_hoc(f"{name}Helper")
    elif not Nd.h.load_file(source):
        raise ConfigurationError(f"Can't load synapse helper {source}")
    _loaded[name] = source, contents
    return f"{name}Helper"


def load_override_helper(name):
    """Load the helper a modoverride names, unless loaded already, e.g. from a models_dir"""
    if name not in _loaded:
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
