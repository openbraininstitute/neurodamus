"""Simulator initialization for an already resolved simulation configuration."""

import logging
from dataclasses import replace
from types import MappingProxyType

from . import NeuronWrapper as Nd
from .configuration import ConfigurationError, Feature, SimulationConfig
from .coreneuron_configuration import CoreNEURONConfig
from neurodamus.utils.logging import log_verbose


class SimulationRuntime:
    """Per-run handles to the process-wide NEURON and CoreNEURON runtime."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.core_config = CoreNEURONConfig(config)
        self.cell_requirements = {}
        self.circuits = config.settings.circuits
        self.connections = config.settings.connections
        self.pc = None
        self.rng_info = None

    def set_cycle_targets(self, nodesets: dict[str, str]):
        """Select this cycle's node sets, never carrying targets over from another cycle."""
        circuits = dict(self.config.settings.circuits)
        for name, circuit in circuits.items():
            population = circuit.target.population_name
            if population in nodesets:
                target = replace(circuit.target, nodeset_name=nodesets[population])
                circuits[name] = replace(circuit, target=target)
        self.circuits = MappingProxyType(circuits)

    def resolve_connections(self, aliases):
        """Resolve aliases and feature restrictions from the original rules for each build."""
        from neurodamus.target_manager import TargetSpec

        features = self.config.cli_options.restrict_features
        if Feature.SpontMinis not in features:
            logging.warning("Disabling SpontMinis (restrict_features)")
        if Feature.SynConfigure not in features:
            logging.warning("Disabling SynConfigure (restrict_features)")

        def resolve_target(name):
            spec = TargetSpec(name, None)
            spec.population = aliases.get(spec.population, spec.population)
            return str(spec)

        self.connections = tuple(
            replace(
                rule,
                source=resolve_target(rule.source),
                destination=resolve_target(rule.destination),
                spont_minis=rule.spont_minis if Feature.SpontMinis in features else None,
                synapse_configure=rule.synapse_configure
                if Feature.SynConfigure in features
                else None,
            )
            for rule in self.config.settings.connections
        )

    def initialize(self):
        """Apply simulator side effects once, before any model-building cycles."""
        if self.pc is not None:
            raise RuntimeError("Simulation runtime already initialized")
        Nd.init()
        _restore_mechanism_defaults(Nd)
        h = Nd.h
        settings = self.config.settings
        run = settings.run
        h.celsius = settings.conditions.celsius
        h.set_v_init(settings.conditions.v_init)
        h.tstop = run.tstop
        h.dt = run.dt
        h.steps_per_ms = 1.0 / h.dt
        _simulator_globals(self.config)
        h.secondorder = run.second_order

        self.rng_info = h.RNGSettings()
        self.rng_info.interpret(
            {
                "BaseSeed": run.base_seed,
                "IonChannelSeed": run.ionchannel_seed,
                "StimulusSeed": run.stimulus_seed,
                "MinisSeed": run.minis_seed,
                "SynapseSeed": run.synapse_seed,
            },
            self.config.use_coreneuron,
        )
        logging.info("User-defined RNG base seed %s", run.base_seed)
        Nd.execute("cvode = new CVode()")
        if self.config.use_coreneuron:
            # Empty ranks need this artificial cell before circuit initialization.
            self.core_config.instantiate_artificial_cell()
        self.pc = Nd.pc


_MECHANISM_DEFAULTS = {}


def _restore_mechanism_defaults(nd):
    """Undo globals changed by a previous run, without resetting loaded mechanisms."""
    for name, value in _MECHANISM_DEFAULTS.items():
        setattr(nd.h, name, value)
    _MECHANISM_DEFAULTS.clear()


def _set_mechanism_global(nd, name, value):
    if name not in _MECHANISM_DEFAULTS:
        _MECHANISM_DEFAULTS[name] = getattr(nd.h, name)
    setattr(nd.h, name, value)


def _simulator_globals(config: SimulationConfig):
    # Randomize GABA_A rise time in GABAABHelper.hoc for ProbGABAAB_EMS synapse model
    # ProbGABAAB_EMS.mod is not mandatory for all models unless "randomize_gaba_rise_time": true
    # in the simulation config file
    if config.settings.conditions.randomize_gaba_rise_time:
        if not hasattr(Nd.h, "ProbGABAAB_EMS"):
            raise ConfigurationError(
                "Cannot enable randomize_gaba_rise_time, missing ProbGABAAB_EMS.mod"
            )
        Nd.load_hoc("GABAABHelper")
        # in GABAABHelper.hoc this is a string
        _set_mechanism_global(
            Nd, "randomize_Gaba_risetime", str(config.settings.conditions.randomize_gaba_rise_time)
        )

    # set the mechanism values
    for suffix, dict_var in config.settings.conditions.mechanisms.items():
        for name, value in dict_var.items():
            key = name + "_" + suffix
            log_verbose("GLOBAL %s = %s", key, value)
            _set_mechanism_global(Nd, key, value)

            if "cao_CR" in key and value != config.settings.conditions.extracellular_calcium:
                logging.warning(
                    "Value of %s (%s) is not the same as extracellular_calcium (%s)",
                    key,
                    value,
                    config.settings.conditions.extracellular_calcium,
                )
