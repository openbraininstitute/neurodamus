import logging
import os
import sys
from pathlib import Path
from time import strftime

from ._engine import EngineBase
from ._mpi import MPI
from ._neuron import _Neuron
from .configuration import GlobalConfig
from neurodamus import __version__
from neurodamus.utils.logging import log_stage, log_verbose, setup_logging

HOCLIB = "neurodamus"  # neurodamus.hoc should be in HOC_LIBRARY_PATH.
LOG_FILENAME = "pydamus_{}.log".format(strftime("%Y-%m-%d_%Hh%M"))


class _NeuronWrapper(_Neuron):
    """A wrapper class representing an instance of Neuron with the required
    neurodamus hoc and mod modules loaded
    """

    __slots__ = ()
    _pc = None

    @property
    def h(self):
        """The neuron hoc interpreter, initializing if needed"""
        self._pc or self._init()
        return self._h

    @classmethod
    def init_logging(cls, log_filename=None, use_color=True):
        """Set up the logging, unless that was done already.

        The rank decides what to log, so this starts NEURON with MPI. It does not load the
        mechanisms and hoc files of neurodamus: ``init`` does.
        """
        if getattr(setup_logging, "logging_initted", False):
            return
        # Neurodamus requires MPI. We still respect NEURON_INIT_MPI though
        _Neuron._init(int(os.environ.get("NEURON_INIT_MPI", "1")))  # if needed, sets cls._h

        log_filename = log_filename or LOG_FILENAME
        if MPI.rank == 0:
            Path(log_filename).parent.mkdir(exist_ok=True, parents=True)
            open(log_filename, "w", encoding="utf-8").close()  # Truncate
        MPI.barrier()  # Sync so that all processes see the file
        setup_logging(GlobalConfig.verbosity, log_filename, MPI.rank, use_color=use_color)
        log_stage(f"Initializing Neurodamus ({__version__}) Logfile: {log_filename}")

    @classmethod
    def _init(cls):
        if cls._pc is not None:
            return
        _Neuron._init(int(os.environ.get("NEURON_INIT_MPI", "1")))  # if needed, sets cls._h
        cls.init_logging()

        # Load mods if not available
        cls._load_nrnmechlibs()
        log_verbose("Mechanisms (mod) library(s) successfully loaded")

        # Load main Hoc
        cls.load_hoc(HOCLIB)

        # Additional libraries introduced in saveUpdate
        sys.path.append(os.environ["HOC_LIBRARY_PATH"])

        # Attempt to instantiate BBSaveState to early detect errors
        cls._h.BBSaveState()
        cls._pc = MPI.pc
        logging.info(" => Neurodamus Mod & Hoc lib loaded.")

        logging.info("Checking for plugins...")
        EngineBase.find_plugins()

    @classmethod
    def _load_nrnmechlibs(cls):
        """Loads the required mods for neurodamus to work

        Two sets are checked:
          1. neurodamus mechanisms: "Extensions" for reports, edges, etc
            (built-in or exclusively from NRNMECH_LIB_PATH)
          2. model mechanisms: BBP synapse mechanisms, print warnings if missing
            (built-in or coming from NRNMECH_LIB_PATH)

        Env vars can also point to several libs separated by ':'
        """

        def check_load_lib(mech, env_lib_path):
            if hasattr(cls._h, mech):
                return True
            mechlib = os.environ.get(env_lib_path)
            if mechlib is None:
                return False

            for libpath in mechlib.split(":"):
                libpath = libpath.strip()
                if os.path.isfile(libpath):
                    logging.info("Loading MECH lib: %s", libpath)
                    cls.load_dll(libpath)
                else:
                    logging.warning("Invalid entry in %s: %s", env_lib_path, libpath)
            return hasattr(cls._h, mech)

        if not check_load_lib("SonataReport", "NRNMECH_LIB_PATH"):
            logging.error(
                "Could not load neurodamus core mech SonataReport.mod from NRNMECH_LIB_PATH"
            )
            sys.exit(1)
        if not check_load_lib("ProbAMPANMDA_EMS", ""):
            logging.warning(
                "Could not find BBP synapse models from NRNMECH_LIB_PATH,"
                " are custom synapse models loaded instead?",
            )

    @property
    def pc(self):
        self._pc or self._init()
        return self._pc

    def init(self):
        self._pc or self._init()


# Singleton
NeuronWrapper = _NeuronWrapper()
