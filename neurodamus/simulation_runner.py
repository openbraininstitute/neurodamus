# Neurodamus
# Copyright 2018 - Blue Brain Project, EPFL
from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

from .core import NeuronWrapper as Nd, run_only_rank0
from .utils.logging import log_verbose


class SimulationRunner:
    """Advance NEURON and write recorded output for a run."""

    def __init__(self, runtime, helper, dump_gids):
        self.config = runtime.config
        self.pc = runtime.pc
        self.helper = helper
        self.dump_gids = dump_gids
        self.last_dump_time = None

    # -
    def solve(self, tstop, save):
        """Call solver with a given stop time (default: whole interval).
        Be sure to have sim_init()'d the simulation beforehand
        """
        tstart = Nd.t
        tstop = tstop or Nd.tstop
        logging.info("Running simulation until t=%d ms", tstop)
        t = tstart
        if self.config.execution.save:
            t = self.config.settings.run.tstop
            self._psolve_loop(t)
            save()
            self.dump_cell_states()
        # Run until the end
        if t < tstop:
            self._psolve_loop(tstop)
            self.dump_cell_states()

        # Final flush
        self.helper.flush()

    # psolve_loop: There was an issue where MPI collective routines for reporting and spike exchange
    # are mixed such that some cpus are blocked waiting to complete reporting while others to
    # finish spike exchange. As a work-around, periodically halt simulation and flush reports
    # Default is 25 ms / cycle
    def _psolve_loop(self, tstop):
        cur_t = round(Nd.t, 2)  # fp innnacuracies could lead to infinitesimal loops
        buffer_t = self.config.execution.buffer_time
        for _ in range(math.ceil((tstop - cur_t) / buffer_t)):
            next_flush = min(tstop, cur_t + buffer_t)
            self.pc.psolve(next_flush)
            cur_t = next_flush
        Nd.t = cur_t

    def sonata_spikes(self, populations, vectors):
        """Write the spike events that occured on each node into a single output SONATA file."""
        output_root = self.config.output_root_path(create=True)
        if hasattr(self.helper, "create_spikefile"):
            # Write spike report for multiple populations if exist
            spike_path = self.config.settings.run.spikes_file

            # Get only the spike file name
            file_name = spike_path.split("/")[-1] if spike_path is not None else "out.h5"

            # create a sonata spike file
            self.helper.create_spikefile(output_root, file_name)
            # write spikes per population
            for (population, population_offset), (spikevec, idvec) in zip(
                populations, vectors, strict=True
            ):
                extra_args = (
                    (population, population_offset) if population else ("All", population_offset)
                )
                self.helper.add_spikes_population(spikevec, idvec, *extra_args)
            # write all spike populations
            self.helper.write_spike_populations()
            # close the spike file
            self.helper.close_spikefile()
        else:
            # fallback: write spike report with one single population "ALL"
            logging.warning(
                "Writing spike reports with multiple populations is not supported. "
                "If needed, please update to a newer version of neurodamus."
            )
            population = self.config.settings.run.population_name or "All"
            spikevec, idvec = vectors[0]
            self.helper.write_spikes(spikevec, idvec, output_root, population)

    def dump_cell_states(self):
        """Dump the _pr_cell_gid cell state if not already done

        We assume that the parallel context is ready. Thus, This function should
        not be called if coreNeuron is employed and we are not at t=0.0.
        """
        assert self.config.use_neuron, "This function can work only with Neuron. Use sim.conf to "
        "instruct coreNeuron to dump a cell state instead."
        if not self.dump_gids:
            return
        if self.last_dump_time == Nd.t:  # avoid duplicating output
            return

        for i in self.dump_gids:
            log_verbose("Dumping info about cell %d", i)

            self.pc.prcellstate(i, f"py_Neuron_t{Nd.t}")

        self.last_dump_time = Nd.t

    @run_only_rank0
    def move_dumpcellstates_to_output_root(self):
        """Check for .corenrn or .nrn files in the current directory
        and move them to self.core_config.output_root_path(create=True).
        """
        current_dir = Path.cwd()
        output_root = Path(self.config.output_root_path(create=True))

        # Iterate through files in the current directory
        for file in current_dir.iterdir():
            if file.suffix in {".corenrn", ".nrn", ".nrndat"}:
                shutil.move(str(file), output_root / file.name)
                logging.info("Moved %s to %s", file.name, output_root)
