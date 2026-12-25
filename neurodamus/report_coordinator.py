# Neurodamus
# Copyright 2018 - Blue Brain Project, EPFL
from __future__ import annotations

import logging
import shutil
from collections import defaultdict
from pathlib import Path

import libsonata

from .core import MPI, NeuronWrapper as Nd, run_only_rank0
from .core.coreneuron_report_config import (
    CoreReportConfig,
    CoreReportConfigEntry,
    coreneuron_report_name,
)
from .report import ReportManager
from .report_parameters import ReportParameters, check_report_parameters, create_report_parameters
from .target_manager import TargetSpec
from .utils.logging import log_stage
from .utils.pyutils import CumulativeError, cache_errors
from .utils.timeit import timeit


class ReportCoordinator:
    """Keep native recording objects alive until this model is cleared."""

    def __init__(self, runtime, circuits, targets, helper):
        self.config = runtime.config
        self.core_config = runtime.core_config
        self.circuits = circuits
        self.targets = targets
        self.helper = helper
        self.reports = None

    # @mpi_no_errors - not required since theres a call inside before make_comm()
    @timeit(name="Enable Reports")
    def enable_reports(self):  # ruff: ignore[complex-structure, too-many-branches, too-many-statements]
        """Iterate over reports defined in the config file and instantiate them."""
        log_stage("Reports Enabling")

        # filter: only the enabled ones
        reports_conf = {
            name: conf for name, conf in self.config.settings.reports.items() if conf.enabled
        }
        self.reports = []

        pop_offsets, alias_pop, _virtual_pop_offsets = (
            self.circuits.write_and_get_population_offsets()
        )
        pop_offsets_alias = pop_offsets, alias_pop

        if self.config.use_coreneuron:
            if self.config.restore_coreneuron:
                # we copy it first. We will proceed to modify
                # it in update_report_config later in one go
                Path(self.core_config.report_config_file_save).parent.mkdir(
                    parents=True, exist_ok=True
                )
                shutil.copy(
                    self.core_config.report_config_file_restore,
                    self.core_config.report_config_file_save,
                )
            else:
                core_report_config = CoreReportConfig()

        # necessary for restore: we need to update the various reports tend
        # we can do it in one go later
        substitutions = defaultdict(dict)
        restore_missing_ok = set()  # compartment-set reports with no points are not saved
        compartment_set_points = defaultdict(int)  # local point lists per report
        cumulative_error = CumulativeError()
        for rep_name, rep_conf in reports_conf.items():
            cumulative_error.is_error_appended = False
            target_spec = TargetSpec(rep_conf.cells, None)
            target = self.targets.get_target(target_spec)

            # Build final config. On errors log, stop only after all reports processed
            rep_params = create_report_parameters(
                sim_end=self.config.settings.run.tstop,
                nd_t=Nd.t,
                output_root=self.config.settings.run.output_root,
                rep_name=rep_name,
                rep_conf=rep_conf,
                target=target,
                buffer_size=self.config.execution.report_buffer_size,
                cumulative_error=cumulative_error,
            )
            if cumulative_error.is_error_appended:
                continue
            check_report_parameters(
                rep_params,
                Nd.dt,
                lfp_active=bool(rep_conf.electrodes_file) and self.config.use_coreneuron,
                cumulative_error=cumulative_error,
            )
            if cumulative_error.is_error_appended:
                continue

            if self.config.restore_coreneuron:
                # keyed as the saved report.conf names the report
                substitutions[coreneuron_report_name(rep_params.name)]["end_time"] = rep_params.end
                if rep_params.type == libsonata.SimulationConfig.Report.Type.compartment_set:
                    restore_missing_ok.add(coreneuron_report_name(rep_params.name))
                continue  # we dont even need to initialize reports

            # With coreneuron direct mode, enable fast membrane current calculation
            # for i_membrane
            if (
                self.config.execution.coreneuron_direct_mode
                and "i_membrane" in rep_params.report_on
            ) or rep_params.type == libsonata.SimulationConfig.Report.Type.lfp:
                Nd.cvode.use_fast_imem(1)

            has_gids = len(self.circuits.global_manager.get_final_gids()) > 0
            if not has_gids:
                self.reports.append(None)
                continue

            report = ReportManager.create(
                params=rep_params,
                use_coreneuron=self.config.use_coreneuron,
                cumulative_error=cumulative_error,
            )
            if cumulative_error.is_error_appended:
                continue
            self._set_point_list_in_rep_params(rep_params, cumulative_error=cumulative_error)
            if cumulative_error.is_error_appended:
                continue
            if rep_params.type == libsonata.SimulationConfig.Report.Type.compartment_set:
                compartment_set_points[rep_name] = len(rep_params.points)

            if self.config.use_coreneuron:
                core_report_config.add_entry(
                    CoreReportConfigEntry.from_report_params(rep_params=rep_params)
                )

            if (
                not self.config.use_coreneuron
                or rep_params.type == libsonata.SimulationConfig.Report.Type.synapse
            ):
                report.setup(
                    rep_params=rep_params,
                    global_manager=self.circuits.global_manager,
                    cumulative_error=cumulative_error,
                )
                if cumulative_error.is_error_appended:
                    continue

            self.reports.append(report)

        if self.config.restore_coreneuron:
            CoreReportConfig.update_file(
                self.core_config.report_config_file_save,
                substitutions,
                missing_ok=restore_missing_ok,
            )

        cumulative_error.raise_if_any()

        MPI.check_no_errors()

        if not self.config.restore_coreneuron:
            self._warn_empty_compartment_set_reports(reports_conf, compartment_set_points)
            if self.config.use_coreneuron:
                self._finalize_corenrn_reports(core_report_config, pop_offsets_alias)
            else:
                self._finalize_nrn_reports()

    @staticmethod
    def _warn_empty_compartment_set_reports(reports_conf, local_points):
        """Warn about compartment-set reports with no points on any rank. Collective."""
        for name, conf in reports_conf.items():
            if conf.type != libsonata.SimulationConfig.Report.Type.compartment_set:
                continue
            if MPI.allreduce(local_points[name], MPI.SUM) == 0:
                logging.warning(
                    "Report %s: compartment set %s matches none of the report's cells",
                    name,
                    conf.compartment_set,
                )

    def _finalize_corenrn_reports(self, core_report_config, pop_offsets_alias):
        core_report_config.gather_compartment_set_points()
        core_report_config.set_pop_offsets(pop_offsets_alias[0])
        core_report_config.set_spike_filename(self.config.settings.run.spikes_file)
        core_report_config.dump(self.core_config.report_config_file_save)

    def _finalize_nrn_reports(self):
        # once all reports are created, we finalize the communicator for any reports
        self.helper.set_max_buffer_size_hint(self.config.execution.report_buffer_size)
        self.helper.make_comm()
        self.helper.prepare_datasets()

    @cache_errors
    def _set_point_list_in_rep_params(self, rep_params: ReportParameters):
        """Dispatcher: it helps to retrieve the points of a target and set them in
        the report parameters.

        Returns: The target list of points
        """
        if rep_params.type == libsonata.SimulationConfig.Report.Type.compartment_set:
            rep_params.points = rep_params.target.get_point_list_from_compartment_set(
                cell_manager=self.targets._cell_manager,
                compartment_set=self.targets.get_compartment_set(rep_params.compartment_set),
            )
        else:
            sections, compartments = rep_params.sections, rep_params.compartments
            if (
                rep_params.type == libsonata.SimulationConfig.Report.Type.summation
                and sections == libsonata.SimulationConfig.Report.Sections.soma
            ):
                sections, compartments = (
                    libsonata.SimulationConfig.Report.Sections.all,
                    libsonata.SimulationConfig.Report.Compartments.all,
                )
            rep_params.points = rep_params.target.get_point_list(
                cell_manager=self.targets._cell_manager,
                section_type=sections,
                compartment_type=compartments,
            )

    @run_only_rank0
    def rename_coreneuron_files(self):
        """Give report files the names the simulation config asks for.

        report.conf holds report names with whitespace replaced (see coreneuron_report_name),
        and CoreNEURON names each report's file after that.
        """
        output_root = Path(self.core_config.output_root)
        for rep_conf in self.config.settings.reports.values():
            if not rep_conf.enabled:
                continue
            file_name = Path(rep_conf.file_name).name
            written = output_root / coreneuron_report_name(file_name)
            if written.name != file_name and written.exists():
                written.rename(output_root / file_name)
                logging.info("Renamed CoreNEURON report %s to %s", written.name, file_name)
