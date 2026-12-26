# https://bbpteam.epfl.ch/project/spaces/display/BGLIB/Neurodamus
# Copyright 2005-2021 Blue Brain Project, EPFL. All rights reserved.
"""Implements coupling artificial stimulus into simulation

New Stimulus classes must be registered for a libsonata input module, using the decorator.
Also, when instantiated by the framework, __init__ is passed three arguments
(1) target_points (2) stim_info: the libsonata input (3) cell_manager. Example

>>> @StimulusManager.register_type(Module.shot_noise)
>>> class ShotNoise:
>>>
>>> def __init__(self, target_points, stim_info: Sonata.ShotNoise, cell_manager):
>>>     for point in target_points:
>>>         gid = point.gid
>>>         cell = cell_manager.get_cell(gid)

"""

from __future__ import annotations

import logging
import re
from math import exp, log
from typing import TYPE_CHECKING

import libsonata
import numpy as np

from .core import NeuronWrapper as Nd, random
from .core.configuration import ConfigurationError, SimConfig
from .core.stimuli import ConductanceSource, CurrentSource, ElectrodeSource
from .io.sonata_config import EField
from .utils.logging import log_verbose

if TYPE_CHECKING:
    from .target_manager import TargetPointList, TargetSpec
    from .utils import compat


Sonata = libsonata.SimulationConfig
Input = Sonata.InputBase
InputType = Input.InputType
Module = Input.Module


class StimulusManager:
    """A manager for synaptic artificial Stimulus."""

    _stim_types = {}

    def __init__(self, target_manager):
        self._target_manager = target_manager
        self._stim_seed = SimConfig.settings.run.stimulus_seed
        self._stimulus = []
        self.reset_helpers()  # reset helpers for multi-cycle builds

    def interpret(self, target_spec, stim_info: Input):
        stim_t = self._stim_types.get(stim_info.module)
        if not stim_t:
            msg = f"No implementation for Stimulus {stim_info.module.name}"
            raise ConfigurationError(msg)
        if self._stim_seed is None and getattr(stim_t, "IsNoise", False):
            logging.warning(
                "StimulusSeed unset (default %d), set explicitly to vary noisy stimuli across runs",
                SimConfig.runtime.rng_info.getStimulusSeed(),
            )
        cell_manager = self._target_manager._cell_manager
        log_verbose("Interpret stimulus")
        target_points = self.get_point_list(target_spec, stim_info, cell_manager)
        stim = stim_t(target_points, stim_info, cell_manager)
        # SpatiallyUniformEField stimulus blocks shares the same singleton object, append once
        if stim not in self._stimulus:
            self._stimulus.append(stim)

    def get_point_list(
        self, target_spec: TargetSpec, stim_info: Input, cell_manager
    ) -> compat.List[TargetPointList]:
        """Return points from target, using a specified compartment set if given.

        Args:
            target_spec: Object providing points.
            stim_info: SONATA input with an optional compartment set.
            cell_manager: Necessary to retrieve references to neuron sections and neurons in general

        Returns:
            compat.List of TargetPointList (one TargetPointList per gid.
            In general it is a jagged array)
        """
        target = self._target_manager.get_target(target_spec)
        if compartment_set_name := stim_info.compartment_set:
            compartment_set = self._target_manager.get_compartment_set(compartment_set_name)
            return target.get_point_list_from_compartment_set(
                cell_manager=cell_manager, compartment_set=compartment_set
            )
        if stim_info.module == Module.spatially_uniform_e_field:
            return target.get_point_list(
                cell_manager=cell_manager,
                section_type=libsonata.SimulationConfig.Report.Sections.all,
                compartment_type=libsonata.SimulationConfig.Report.Compartments.all,
            )
        return target.get_point_list(
            cell_manager=cell_manager,
            section_type=libsonata.SimulationConfig.Report.Sections.soma,
            compartment_type=libsonata.SimulationConfig.Report.Compartments.center,
        )

    @staticmethod
    def reset_helpers():
        ShotNoise.stim_count = 0
        Noise.stim_count = 0
        OrnsteinUhlenbeck.stim_count = 0

    @classmethod
    def register_type(cls, module: Module):
        """Registers a new class as the handler for a libsonata input module"""

        def register(handler):
            cls._stim_types[module] = handler
            return handler

        return register

    def saveStatePreparation(self, ss_obj):
        for stim in self._stimulus:
            ss_obj.ignore(stim)


class BaseStim:
    """Barebones stimulus class"""

    IsNoise = False

    def __init__(self, _target_points: list[TargetPointList], stim_info: Input, _cell_manager):
        self.duration = stim_info.duration  # duration [ms]
        self.delay = stim_info.delay  # start time [ms]
        self.represents_physical_electrode = getattr(
            stim_info, "represents_physical_electrode", False
        )


@StimulusManager.register_type(Module.ornstein_uhlenbeck)
class OrnsteinUhlenbeck(BaseStim):
    """Ornstein-Uhlenbeck process, injected as current or conductance"""

    IsNoise = True
    stim_count = 0  # global count for seeding

    def __init__(
        self,
        target_points: list[TargetPointList],
        stim_info: Sonata.OrnsteinUhlenbeck,
        cell_manager,
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # sources go here

        if not self.parse_check_all_parameters(stim_info):
            return  # nothing to do, stim is a no-op

        # setup random seeds
        seed1 = OrnsteinUhlenbeck.stim_count + 2997  # stimulus block seed
        seed2 = SimConfig.runtime.rng_info.getStimulusSeed() + 291204  # stimulus type seed
        seed3 = (lambda x: x + 123) if self.seed is None else (lambda _x: self.seed)  # GID seed

        # apply stim to each point in target_points
        for target_point_list in target_points:
            gid = target_point_list.gid
            cell = cell_manager.get_cell(gid)

            self.compute_parameters(cell)

            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                rng = random.Random123(
                    seed1,
                    seed2,
                    seed3(
                        gid + 1
                    ),  # keep +1 to match legacy 1-based Neurodamus for reproducibility
                )  # setup RNG
                if stim_info.input_type == InputType.conductance:
                    cs = ConductanceSource(
                        reversal=self.reversal,
                        delay=self.delay,
                        rng=rng,
                        represents_physical_electrode=self.represents_physical_electrode,
                    )
                else:
                    cs = CurrentSource(
                        delay=self.delay,
                        rng=rng,
                        represents_physical_electrode=self.represents_physical_electrode,
                    )

                cs.add_ornstein_uhlenbeck(
                    tau=self.tau,
                    sigma=self.sigma,
                    mean=self.mean,
                    duration=self.duration,
                    dt=self.dt,
                )
                # attach source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save source

        OrnsteinUhlenbeck.stim_count += 1  # increment global count

    def parse_check_all_parameters(self, stim_info: Sonata.OrnsteinUhlenbeck):
        self.dt = stim_info.dt  # stimulus timestep [ms]
        if self.dt <= 0:
            raise Exception(f"{self.__class__.__name__} time-step must be positive")

        self.reversal = stim_info.reversal  # reversal potential [mV]

        if stim_info.input_type not in {InputType.current_clamp, InputType.conductance}:
            raise Exception(
                f"{self.__class__.__name__} must be used with mode Current or Conductance"
            )

        self.tau = stim_info.tau  # relaxation time [ms]
        if self.tau < 0:
            raise Exception(f"{self.__class__.__name__} relaxation time must be non-negative")

        # parse and check stimulus-specific parameters
        if not self.parse_check_stim_parameters(stim_info):
            return False  # nothing to do, stim is a no-op

        self.seed = stim_info.random_seed  # random seed override

        return True

    def parse_check_stim_parameters(self, stim_info: Sonata.OrnsteinUhlenbeck):
        self.sigma = stim_info.sigma  # signal stdev [uS]
        if self.sigma <= 0:
            raise Exception(f"{self.__class__.__name__} standard deviation must be positive")

        self.mean = stim_info.mean  # signal mean [uS]
        if self.mean < 0 and abs(self.mean) > 2 * self.sigma:
            logging.warning("%s signal is mostly zero", self.__class__.__name__)

        return True

    def compute_parameters(self, cell):
        # nothing to do
        pass


@StimulusManager.register_type(Module.relative_ornstein_uhlenbeck)
class RelativeOrnsteinUhlenbeck(OrnsteinUhlenbeck):
    """Ornstein-Uhlenbeck process, injected as current or conductance,
    relative to cell threshold current or inverse input resistance
    """

    def parse_check_stim_parameters(self, stim_info: Sonata.RelativeOrnsteinUhlenbeck):
        self.mean_perc = stim_info.mean_percent
        self.sigma_perc = stim_info.sd_percent

        if stim_info.input_type == InputType.current_clamp:
            self.get_relative = lambda x: x.getThreshold()
        else:
            self.get_relative = lambda x: 1.0 / x.input_resistance

        return True

    def compute_parameters(self, cell):
        # threshold current [nA] or inverse input resistance [uS]
        rel_prop = self.get_relative(cell)

        self.sigma = (self.sigma_perc / 100) * rel_prop  # signal stdev [nA or uS]
        if self.sigma <= 0:
            raise Exception(f"{self.__class__.__name__} standard deviation must be positive")

        self.mean = (self.mean_perc / 100) * rel_prop  # signal mean [nA or uS]
        if self.mean < 0 and abs(self.mean) > 2 * self.sigma:
            logging.warning("%s signal is mostly zero", self.__class__.__name__)

        return True


@StimulusManager.register_type(Module.shot_noise)
class ShotNoise(BaseStim):
    """ShotNoise stimulus handler implementing Poisson shot noise
    with bi-exponential response and gamma-distributed amplitudes
    """

    IsNoise = True
    stim_count = 0  # global count for seeding

    def __init__(
        self, target_points: list[TargetPointList], stim_info: Sonata.ShotNoise, cell_manager
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # CurrentSource's go here

        if not self.parse_check_all_parameters(stim_info):
            return  # nothing to do, stim is a no-op

        # setup random seeds
        seed1 = ShotNoise.stim_count + 2997  # stimulus block seed
        seed2 = SimConfig.runtime.rng_info.getStimulusSeed() + 19216  # stimulus type seed
        seed3 = (lambda x: x + 123) if self.seed is None else (lambda _x: self.seed)  # GID seed

        # apply stim to each point in target_points
        for target_point_list in target_points:
            gid = target_point_list.gid
            cell = cell_manager.get_cell(gid)

            self.compute_parameters(cell)

            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                rng = random.Random123(
                    seed1,
                    seed2,
                    seed3(
                        gid + 1
                    ),  # keep +1 to match legacy 1-based Neurodamus for reproducibility
                )  # setup RNG
                # generate shot noise current source
                if stim_info.input_type == InputType.conductance:
                    cs = ConductanceSource(
                        reversal=self.reversal,
                        delay=self.delay,
                        rng=rng,
                        represents_physical_electrode=self.represents_physical_electrode,
                    )
                else:
                    cs = CurrentSource(
                        delay=self.delay,
                        rng=rng,
                        represents_physical_electrode=self.represents_physical_electrode,
                    )
                cs.add_shot_noise(
                    tau_D=self.tau_D,
                    tau_R=self.tau_R,
                    rate=self.rate,
                    amp_mean=self.amp_mean,
                    amp_var=self.amp_var,
                    duration=self.duration,
                    dt=self.dt,
                )
                # attach current source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save CurrentSource

        ShotNoise.stim_count += 1  # increment global count

    def parse_check_all_parameters(self, stim_info: Sonata.ShotNoise):
        if stim_info.input_type not in {InputType.current_clamp, InputType.conductance}:
            raise Exception(
                f"{self.__class__.__name__} must be used with mode Current or Conductance"
            )

        self.reversal = stim_info.reversal  # reversal potential [mV]

        # time parameters
        self.dt = stim_info.dt  # stimulus timestep [ms]
        if self.dt <= 0:
            raise Exception(f"{self.__class__.__name__} time-step must be positive")

        ntstep = int(self.duration / self.dt)  # number of timesteps [1]
        if ntstep == 0:
            return False  # nothing to do, stim is a no-op

        # bi-exponential parameters
        self.tau_R = stim_info.rise_time  # rise time [ms]
        self.tau_D = stim_info.decay_time  # decay time [ms]
        if self.tau_R >= self.tau_D:
            klass = self.__class__.__name__
            raise Exception(f"{klass} bi-exponential rise time must be smaller than decay time")

        # parse and check stimulus-specific parameters
        if not self.parse_check_stim_parameters(stim_info):
            return False  # nothing to do, stim is a no-op

        # seed
        self.seed = stim_info.random_seed  # random seed override

        return True

    def parse_check_stim_parameters(self, stim_info: Sonata.ShotNoise):
        """Parse parameters for ShotNoise stimulus"""
        # event rate of Poisson process [Hz]
        self.rate = float(stim_info.rate)

        # mean amplitude of shots [nA or uS]
        # when negative we invert the sign of the current
        self.amp_mean = stim_info.amp_mean
        if self.amp_mean == 0:
            raise Exception(f"{self.__class__.__name__} amplitude mean must be non-zero")

        # variance of amplitude of shots [nA^2 or uS^2]
        self.amp_var = stim_info.amp_var
        if self.amp_var <= 0:
            raise Exception(f"{self.__class__.__name__} amplitude variance must be positive")

        return self.rate > 0  # no-op if rate == 0

    def compute_parameters(self, cell):
        # nothing to do
        pass

    def params_from_mean_sd(self, mean, sd):
        """Compute bi-exponential shot noise parameters from desired mean and std. dev. of signal.

        Analytical result derived from a generalization of Campbell's theorem present in
        Rice, S.O., "Mathematical Analysis of Random Noise", BSTJ 23, 3 Jul 1944.
        """
        # bi-exponential time to peak [ms]
        t_peak = log(self.tau_D / self.tau_R) / (1 / self.tau_R - 1 / self.tau_D)
        # bi-exponential peak height [1]
        F_peak = exp(-t_peak / self.tau_D) - exp(-t_peak / self.tau_R)

        # utility constants
        Xi = (self.tau_D - self.tau_R) / F_peak
        A = 1 / (self.tau_D + self.tau_R)
        B = 1 / ((self.tau_D + 2 * self.tau_R) * (2 * self.tau_D + self.tau_R))

        # skewness
        skew_bnd_min = (8 / 3) * (B / A**2) * (sd / mean)
        skew = (1 + self.rel_skew) * skew_bnd_min
        if skew < skew_bnd_min or skew > 2 * skew_bnd_min:
            raise Exception(f"{self.__class__.__name__} skewness out of bounds")

        # cumulants
        lambda2_1 = sd**2 / mean  # lambda2 over lambda1
        lambda3_2 = sd * skew  # lambda3 over lambda2
        theta1pk = 2 / (A * Xi) * lambda2_1  # = (1 + k) * theta
        theta2pk = (3 * A) / (4 * B * Xi) * lambda3_2  # = (2 + k) * theta

        # derived parameters
        self.amp_mean = 2 * theta1pk - theta2pk  # mean amplitude [nA or uS]
        self.amp_var = self.amp_mean * (theta2pk - theta1pk)  # variance of amplitude [nA^2 or uS^2]
        rate_ms = mean / (self.amp_mean * Xi)  # event rate in 1 / ms
        self.rate = rate_ms * 1000  # event rate in 1 / s [Hz]


@StimulusManager.register_type(Module.relative_shot_noise)
class RelativeShotNoise(ShotNoise):
    """RelativeShotNoise stimulus handler, same as ShotNoise
    but parameters relative to cell threshold current or inverse input resistance
    """

    def parse_check_stim_parameters(self, stim_info: Sonata.RelativeShotNoise):
        """Parse parameters for RelativeShotNoise stimulus"""
        # signal mean as percent of cell's threshold [1],
        # when negative we invert the sign of the current
        self.mean_perc = stim_info.mean_percent

        # signal standard deviation as percent of cell's threshold [1]
        self.sd_perc = stim_info.sd_percent
        if self.sd_perc <= 0:
            raise Exception(f"{self.__class__.__name__} stdev percent must be positive")
        if self.sd_perc < 1:
            logging.warning(
                "%s stdev percent too small gives a very high event rate", self.__class__.__name__
            )

        # relative skewness of signal as a [0,1] fraction [1]
        self.rel_skew = stim_info.relative_skew
        if self.rel_skew < 0.0 or self.rel_skew > 1.0:
            raise Exception(f"{self.__class__.__name__} relative skewness must be in [0,1]")

        if stim_info.input_type == InputType.current_clamp:
            self.get_relative = lambda x: x.getThreshold()
        else:
            self.get_relative = lambda x: 1.0 / x.input_resistance

        return self.mean_perc != 0  # no-op if mean_perc == 0

    def compute_parameters(self, cell):
        # threshold current [nA] or inverse input resistance [uS]
        rel_prop = self.get_relative(cell)
        mean = (self.mean_perc / 100) * rel_prop  # desired mean [nA or uS]
        sd = (self.sd_perc / 100) * rel_prop  # desired standard deviation [nA or uS]
        super().params_from_mean_sd(mean, sd)


@StimulusManager.register_type(Module.absolute_shot_noise)
class AbsoluteShotNoise(ShotNoise):
    """AbsoluteShotNoise stimulus handler, same as ShotNoise
    but parameters from given mean and std. dev.
    """

    def parse_check_stim_parameters(self, stim_info: Sonata.AbsoluteShotNoise):
        """Parse parameters for AbsoluteShotNoise stimulus"""
        # signal mean [nA]
        self.mean = stim_info.mean

        # signal standard deviation [nA]
        self.sd = stim_info.sigma
        if self.sd <= 0:
            raise Exception(f"{self.__class__.__name__} stdev must be positive")

        # relative skewness of signal as a [0,1] fraction [1]
        self.rel_skew = stim_info.relative_skew
        if self.rel_skew < 0.0 or self.rel_skew > 1.0:
            raise Exception(f"{self.__class__.__name__} relative skewness must be in [0,1]")

        return True

    def compute_parameters(self, cell):
        super().params_from_mean_sd(self.mean, self.sd)


@StimulusManager.register_type(Module.linear)
class Linear(BaseStim):
    """Injects a linear current ramp."""

    def __init__(
        self, target_points: list[TargetPointList], stim_info: Sonata.Linear, cell_manager
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # CurrentSource's go here

        if not self.parse_check_all_parameters(stim_info):
            return  # nothing to do, stim is a no-op

        # apply stim to each point in target_points
        for target_point_list in target_points:
            gid = target_point_list.gid
            cell = cell_manager.get_cell(gid)

            self.compute_parameters(cell)

            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                # generate ramp current source
                cs = CurrentSource(
                    delay=self.delay,
                    represents_physical_electrode=self.represents_physical_electrode,
                ).add_ramp(
                    amp1=self.amp_start,
                    amp2=self.amp_end,
                    duration=self.duration,
                )
                # attach current source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save CurrentSource

    def parse_check_all_parameters(self, stim_info: Sonata.Linear):
        # Amplitude at start
        self.amp_start = stim_info.amp_start

        # Amplitude at end (optional, else same as start)
        self.amp_end = stim_info.amp_end

        return self.amp_start != 0 or self.amp_end != 0  # no-op if both 0

    def compute_parameters(self, cell):
        pass  # nothing to do


@StimulusManager.register_type(Module.hyperpolarizing)
class Hyperpolarizing(Linear):
    """Injects a constant step with a cell's hyperpolarizing current."""

    @staticmethod
    def parse_check_all_parameters(_stim_info: Sonata.Hyperpolarizing):
        return True

    def compute_parameters(self, cell):
        hypamp = cell.getHypAmp()
        self.amp_start = hypamp
        self.amp_end = hypamp


@StimulusManager.register_type(Module.relative_linear)
class RelativeLinear(Linear):
    """Injects a linear current ramp relative to cell threshold."""

    def parse_check_all_parameters(self, stim_info: Sonata.RelativeLinear):
        # Amplitude at start as percent of threshold
        self.perc_start = stim_info.percent_start

        # Amplitude at end as percent of threshold (optional, else same as start)
        self.perc_end = stim_info.percent_end

        return self.perc_start != 0 or self.perc_end != 0  # no-op if both 0

    def compute_parameters(self, cell):
        threshold = cell.getThreshold()
        # here we use parentheses to match HOC exactly
        self.amp_start = threshold * (self.perc_start / 100)
        self.amp_end = threshold * (self.perc_end / 100)


@StimulusManager.register_type(Module.subthreshold)
class SubThreshold(Linear):
    """Injects a current step at some percent below a cell's threshold."""

    def parse_check_all_parameters(self, stim_info: Sonata.Subthreshold):
        # amplitude as percent below threshold = 100%
        self.perc_less = stim_info.percent_less

        return True

    def compute_parameters(self, cell):
        threshold = cell.getThreshold()
        # here we use parentheses to match HOC exactly
        self.amp_start = threshold * (100 - self.perc_less) / 100
        self.amp_end = self.amp_start


@StimulusManager.register_type(Module.noise)
class Noise(BaseStim):
    """Inject a noisy (gaussian) current step, relative to cell threshold or not."""

    IsNoise = True
    stim_count = 0  # global count for seeding

    def __init__(self, target_points: list[TargetPointList], stim_info: Sonata.Noise, cell_manager):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # CurrentSource's go here

        self.parse_check_all_parameters(stim_info)

        sim_dt = float(SimConfig.settings.run.dt)  # simulation time-step [ms]

        # apply stim to each point in target_points
        for target_point_list in target_points:
            gid = target_point_list.gid
            cell = cell_manager.get_cell(gid)

            self.compute_parameters(cell)

            rng = random.Random123(
                Noise.stim_count + 100,
                SimConfig.runtime.rng_info.getStimulusSeed() + 500,
                gid + 300 + 1,  # keep +1 to match legacy 1-based Neurodamus for reproducibility
            )

            # draw already used numbers
            if self.delay > 0:
                self.draw_already_used_numbers(rng, sim_dt)

            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                # generate noise current source
                cs = CurrentSource(
                    delay=self.delay,
                    rng=rng,
                    represents_physical_electrode=self.represents_physical_electrode,
                ).add_noise(
                    mean=self.mean,
                    variance=self.var,
                    duration=self.duration,
                    dt=self.dt,
                )
                # attach current source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save CurrentSource

        Noise.stim_count += 1  # increment global count

    def parse_check_all_parameters(self, stim_info: Sonata.Noise):
        self.dt = 0.5  # stimulus timestep [ms], not configurable in SONATA

        if stim_info.mean is not None:
            self.is_relative = False
            self.mean = stim_info.mean  # noise current mean [nA]

            self.var = stim_info.variance  # noise current variance [nA]
            if self.var <= 0:
                raise Exception(f"{self.__class__.__name__} variance must be positive")
        else:
            self.is_relative = True
            # noise current mean as percent of threshold
            self.mean_perc = stim_info.mean_percent

            # noise current variance as percent of threshold
            self.var_perc = stim_info.variance
            if self.var_perc <= 0:
                raise Exception(f"{self.__class__.__name__} variance percent must be positive")

        return True

    def compute_parameters(self, cell):
        if self.is_relative:
            threshold = cell.getThreshold()  # threshold current [nA]
            # here threshold MUST be first factor to match HOC exactly
            self.mean = threshold * self.mean_perc / 100
            # note that here variance has units of nA, not nA^2
            self.var = threshold * self.var_perc / 100

    def draw_already_used_numbers(self, rng, dt):
        prev_t = 0
        tstep = self.duration - dt

        while prev_t < self.delay - dt:
            next_t = min(prev_t + tstep, self.delay - dt)

            tvec = Nd.h.Vector()
            tvec.indgen(prev_t, next_t, self.dt)
            stim = Nd.h.Vector(len(tvec))
            stim.setrand(rng)

            prev_t = next_t + dt


@StimulusManager.register_type(Module.pulse)
class Pulse(BaseStim):
    """Inject a pulse train with given amplitude, frequency and width."""

    def __init__(self, target_points: list[TargetPointList], stim_info: Sonata.Pulse, cell_manager):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # CurrentSource's go here

        if not self.parse_check_all_parameters(stim_info):
            return  # nothing to do, stim is a no-op

        # apply stim to each point in target_points
        for target_point_list in target_points:
            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                # generate pulse train current source
                cs = CurrentSource(
                    delay=self.delay,
                    represents_physical_electrode=self.represents_physical_electrode,
                ).add_train(
                    amp=self.amp,
                    frequency=self.freq,
                    pulse_duration=self.width,
                    total_duration=self.duration,
                )
                # attach current source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save CurrentSource

    def parse_check_all_parameters(self, stim_info: Sonata.Pulse):
        self.amp = stim_info.amp_start  # amplitude [nA]
        self.freq = stim_info.frequency  # frequency [Hz]
        self.width = stim_info.width  # pulse width [ms]

        return self.freq > 0 and self.width > 0  # no-op if any is 0


@StimulusManager.register_type(Module.sinusoidal)
class Sinusoidal(BaseStim):
    """Inject a sinusoidal current with given amplitude and frequency."""

    def __init__(
        self, target_points: list[TargetPointList], stim_info: Sonata.Sinusoidal, cell_manager
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # CurrentSource's go here

        if not self.parse_check_all_parameters(stim_info):
            return  # nothing to do, stim is a no-op

        # apply stim to each point in target_points
        for target_point_list in target_points:
            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                # generate sinusoidal current source
                cs = CurrentSource(
                    delay=self.delay,
                    represents_physical_electrode=self.represents_physical_electrode,
                ).add_sin(
                    amp=self.amp,
                    total_duration=self.duration,
                    freq=self.freq,
                    step=self.dt,
                )
                # attach current source to section
                cs.attach_to(section=sc.sec, position=target_point_list.x[sec_id])
                self.stimList.append(cs)  # save CurrentSource

    def parse_check_all_parameters(self, stim_info: Sonata.Sinusoidal):
        self.dt = stim_info.dt  # stimulus timestep [ms]
        if self.dt <= 0:
            raise Exception(f"{self.__class__.__name__} time-step must be positive")

        self.amp = stim_info.amp_start  # amplitude [nA]
        self.freq = stim_info.frequency  # frequency [Hz]

        return self.freq > 0  # no-op if 0


@StimulusManager.register_type(Module.seclamp)
class SEClamp(BaseStim):
    """Apply a single electrode voltage clamp."""

    def __init__(
        self, target_points: list[TargetPointList], stim_info: Sonata.Seclamp, cell_manager
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []  # SEClamp's go here

        self.parse_check_all_parameters(stim_info)

        # apply stim to each point in target_points
        for target_point_list in target_points:
            for sec_id, sc in enumerate(target_point_list.sclst):
                # skip sections not in this split
                if not sc.exists():
                    continue

                # create single electrode voltage clamp at location
                seclamp = Nd.h.SEClamp(target_point_list.x[sec_id], sec=sc.sec)

                seclamp.rs = self.rs
                seclamp.dur1 = self.duration
                seclamp.amp1 = self.vhold
                if self.voltage_vec and self.time_vec:
                    self.voltage_vec.play(seclamp._ref_amp1, self.time_vec, 0)
                self.stimList.append(seclamp)  # save SEClamp

    def parse_check_all_parameters(self, stim_info: Sonata.Seclamp):
        self.vhold = stim_info.voltage  # holding voltage [mV]
        self.rs = stim_info.series_resistance  # series resistance [MOhm]
        self.voltage_vec = Nd.h.Vector(stim_info.voltage_levels)
        duration_levels = np.array(stim_info.duration_levels)
        self.time_vec = Nd.h.Vector(np.cumsum(duration_levels))
        if self.delay > 0:
            logging.warning("%s ignores delay", self.__class__.__name__)


@StimulusManager.register_type(Module.spatially_uniform_e_field)
class SpatiallyUniformEField:
    """Inject a spatially-uniform, temporally-oscillating extracellular potential field.
    The potential field is defined as the sum of multiple potential fields which vary cosinusoidally
    in time, and whose spatial gradient (i.e., E field) is constant.
    Note: Uses singleton pattern, one instance per MPI process.
    Multiple stimulus blocks are consolidated per cell to create a unified stimulus.
    """

    _instance = None
    _initialized = False

    def __new__(cls, *_args, **_kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        target_points: list[TargetPointList],
        stim_info: Sonata.SpatiallyUniformEField,
        cell_manager,
    ):
        if self._initialized:
            self.add_new_stimuli(target_points, stim_info, cell_manager)
            return

        self.stimList = {}  # map of {gid: ElectrodeSource}
        self.add_new_stimuli(target_points, stim_info, cell_manager)
        self._initialized = True

    def add_new_stimuli(
        self, target_points, stim_info: Sonata.SpatiallyUniformEField, cell_manager
    ):
        """Process stimulus block for target cells.
        Creates ElectrodeSource for new cells or merges with existing stimuli.
        """
        # The integrator needs timing repeated per field, not just per input.
        fields = [
            EField(
                ex=field.Ex,
                ey=field.Ey,
                ez=field.Ez,
                frequency=field.frequency,
                phase=field.phase,
                delay=stim_info.delay,
                duration=stim_info.duration,
                ramp_up_time=stim_info.ramp_up_time,
                ramp_down_time=stim_info.ramp_down_time,
            )
            for field in stim_info.fields
        ]
        for target_point_list in target_points:
            es = ElectrodeSource(fields)
            gid = target_point_list.gid
            if gid in self.stimList:
                self.stimList[gid] += es
            else:
                self.stimList[gid] = es

    @classmethod
    def apply_all_stimuli(cls, cell_manager):
        """Apply all consolidated stimuli to their segments.
        Computes segment displacements on the fly from cell geometry.
        """
        assert cls._instance, (
            "SpatiallyUniformEField is a singleton but was never instantiated. "
            "Probably interpret() was not called before apply_all_stimuli()."
        )
        for gid, es in cls._instance.stimList.items():
            cell = cell_manager.get_cell(gid)

            # Compute segment displacements from the ground point (soma barycenter)
            all_seg_points = cell.compute_segment_global_coordinates()
            local_seg_points = cell.compute_segment_local_coordinates()
            soma_name = cell.CellRef.soma[0].name()
            soma_global_position = np.array(all_seg_points[soma_name]).mean(axis=0)
            soma_local_position = np.array(local_seg_points[soma_name]).mean(axis=0)

            def local_to_global(pos, cell=cell, soma_local_position=soma_local_position):
                return cell.local_to_global_coord_mapping(np.vstack([soma_local_position, pos]))[1]

            segment_displacements = []
            for sec in cell.CellRef.all:
                for seg in sec:
                    segment_position = (
                        cls.get_segment_position(
                            all_seg_points[sec.name()],
                            soma_local_position,
                            sec,
                            seg.x,
                            local_to_global,
                        )
                        if "soma" not in sec.name()
                        else soma_global_position
                    )
                    displacement_vec = (segment_position - soma_global_position) * 1e-6
                    segment_displacements.append((seg, displacement_vec))

            es.apply_segment_potentials(segment_displacements)

    @staticmethod
    def get_segment_position(sec_seg_points, soma_local_position, section, x, func_loc2glob=None):
        """Get the global coordinates of the segment.
        For axon and myelin, intepolate along the y-axis of the local soma coordinates,
        and then convert to global coordinates.

        Args:
            sec_seg_points: segment global positions in the current section
            soma_local_position: soma local position to interpolate axon and myelin position
            section: hoc section
            x : x: offset along the section, in [0, 1]
            func_loc2glob: function to convert local coordinates to global ones for axon and myelin,
                              return the local coordinates if None
        Returns:
            global coordinates [x, y, z], type np.array
        """
        if not section.n3d():  # Axonal segments don't have 3d points associated, so we guess
            if "axon" in section.name():
                pattern = r"axon\[(\d+)\]$"
                if match := re.search(pattern, section.name()):
                    axon_index = int(match.group(1))
                    local_positions = SpatiallyUniformEField.interp_axon_positions(
                        x, axon_index, soma_local_position
                    )
                    return func_loc2glob(local_positions) if func_loc2glob else local_positions
            elif "myelin" in section.name():
                pattern = r"myelin\[(\d+)\]$"
                if match := re.search(pattern, section.name()):
                    myelin_index = int(match.group(1))
                    local_positions = SpatiallyUniformEField.interp_myelin_positions(
                        x, myelin_index, soma_local_position
                    )
                    return func_loc2glob(local_positions) if func_loc2glob else local_positions
            else:
                raise ValueError(f"section {section.name()} has no 3d points defined")
        else:
            seg_index = int(np.floor((len(sec_seg_points) - 1) * x))
            return sec_seg_points[seg_index]
        return None

    @staticmethod
    def interp_axon_positions(x, axon_index, soma_position):
        """Interpolate the coordinates of the axon segment for the given x,
        because of no 3d point for the new axons.
        Assume that the axon is oriented along the y-axis from soma, 30 um displaced for 1st axon,
        60 um for 2nd axon, the same x- and z-coordinates as soma.
        x=0 is soma, and x=1 is the end of the axon section.
        """
        if axon_index > 1:
            raise ValueError("More than 2 axon sections exist!")
        xpos = [soma_position[0], soma_position[0]]
        ypos = [
            soma_position[1] - 30 * int(axon_index),
            soma_position[1] - 30 * int(axon_index + 1),
        ]
        zpos = [soma_position[2], soma_position[2]]
        lens = [0, 1]

        # Interpolate the coordinates for the given location x along the segment
        seg_x = np.interp(x, lens, xpos)
        seg_y = np.interp(x, lens, ypos)
        seg_z = np.interp(x, lens, zpos)

        return np.array([seg_x, seg_y, seg_z])

    @staticmethod
    def interp_myelin_positions(x, myelin_index, soma_position):
        """Interpolate the coordinates of the myelin segment for the given x,
        because of no 3d point for the new myelin section.
        Assume that the myelin is oriented along the y-axis from soma,
        1000 um displaced after the 2nd axon, i.e. [soma-60, soma-1000]
        """
        if myelin_index > 0:
            raise ValueError("More than 1 myelin section exist!")
        xpos = [soma_position[0], soma_position[0]]
        ypos = [
            (soma_position[1] - 60) - 1000 * int(myelin_index),
            (soma_position[1] - 60) - 1000 * int(myelin_index + 1),
        ]
        zpos = [soma_position[2], soma_position[2]]
        lens = [0, 1]

        # Interpolate the coordinates for the given location x along the segment
        seg_x = np.interp(x, lens, xpos)
        seg_y = np.interp(x, lens, ypos)
        seg_z = np.interp(x, lens, zpos)

        return np.array([seg_x, seg_y, seg_z])


@StimulusManager.register_type(Module.replay)
class Replay(BaseStim):
    """Replay a SONATA compartment report onto the soma center."""

    def __init__(
        self, target_points: list[TargetPointList], stim_info: Sonata.Replay, cell_manager
    ):
        super().__init__(target_points, stim_info, cell_manager)

        self.stimList = []
        self.parse_check_all_parameters(stim_info)

        report = libsonata.ElementReportReader(self.path)
        populations = set(report.get_population_names())

        for target_point_list in target_points:
            if not target_point_list.sclst:
                continue

            gid = target_point_list.gid
            pop_name, pop_offset = cell_manager.getPopulationInfo(gid)
            if pop_name not in populations:
                continue

            raw_gid = gid - pop_offset
            frame = self._read_gid_soma_report(report[pop_name], raw_gid)

            if not len(frame.times):
                continue

            sample_times = np.asarray(frame.times, dtype=float)
            sample_times -= sample_times[0]
            sample_values = frame.data[:, 0]

            cs = CurrentSource(
                delay=self.delay,
                represents_physical_electrode=self.represents_physical_electrode,
                interpolate=stim_info.interpolate,
            ).add_samples(
                sample_times,
                sample_values,
                duration=float(sample_times[-1]),
            )
            cs.attach_to(target_point_list.sclst[0].sec, target_point_list.x[0])
            self.stimList.append(cs)

    def parse_check_all_parameters(self, stim_info: Sonata.Replay):
        if stim_info.input_type != InputType.current_clamp:
            raise ConfigurationError(f"{self.__class__.__name__} only supports mode Current")

        self.path = stim_info.path
        if not self.path:
            raise ConfigurationError(
                f"{self.__class__.__name__} requires a Path to a SONATA report"
            )

    def _read_gid_soma_report(self, population_report, raw_gid):
        tstart, tstop, _tstep = population_report.times
        if self.duration > 0:
            tstop = min(tstop, tstart + self.duration)
        frame = population_report.get(libsonata.Selection([raw_gid]), tstart=tstart, tstop=tstop)
        return frame
