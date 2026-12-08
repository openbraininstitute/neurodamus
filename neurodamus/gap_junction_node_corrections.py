"""Per-cell gap junction corrections stored in the nodes file.

Optional ``dynamics_params`` of a biophysical node population (SONATA extension,
"Gap junction corrections"), applied when its electrical edges onto itself are instantiated:

- ``gj_g_pas``: leak conductance (S/cm2) set on all sections, replacing the template value.
- ``gj_holding_current``: constant somatic current (nA), added to any other input.

Cells with NaN values are left unchanged.
"""

import logging

import libsonata
import numpy as np

from .core import MPI, NeuronWrapper as Nd

G_PAS_ATTR = "gj_g_pas"
HOLDING_ATTR = "gj_holding_current"


def apply_node_corrections(cell_manager, *, skip_g_pas=False, skip_holding=False):
    """Apply ``gj_g_pas`` / ``gj_holding_current`` to the local cells of ``cell_manager``.

    ``skip_g_pas`` / ``skip_holding`` are set by the legacy beta_features: when the equivalent
    legacy file is used, which then takes precedence, or (holding) in ``find_holding_current``.

    Returns:
        A dict {gid: IClamp} of the holding currents created; it must be kept alive.
    """
    pop_name = cell_manager.population_name
    nodes_file = cell_manager._circuit_conf.CellLibraryFile
    population = libsonata.NodeStorage(nodes_file).open_population(pop_name)
    if not {G_PAS_ATTR, HOLDING_ATTR} & set(population.dynamics_attribute_names):
        return {}

    n_g_pas = 0
    holding_ic_per_gid = {}
    for attr, skip in ((G_PAS_ATTR, skip_g_pas), (HOLDING_ATTR, skip_holding)):
        if attr not in population.dynamics_attribute_names:
            continue
        if skip:
            logging.warning("Population %s: %s skipped because of beta_features", pop_name, attr)
            continue
        for gid, value in _finite_values(cell_manager, population, attr):
            cell = cell_manager.getCell(gid)
            if attr == G_PAS_ATTR:
                _set_g_pas(cell, value)
                n_g_pas += 1
            else:
                iclamp = Nd.h.IClamp(0.5, sec=cell.soma[0])
                iclamp.dur = 9e9
                iclamp.amp = value
                holding_ic_per_gid[gid] = iclamp

    logging.info(
        "Gap junction node corrections on %s: %s=%d cells, %s=%d cells",
        pop_name,
        G_PAS_ATTR,
        int(MPI.py_sum(n_g_pas, 0)),
        HOLDING_ATTR,
        int(MPI.py_sum(len(holding_ic_per_gid), 0)),
    )
    return holding_ic_per_gid


def _finite_values(cell_manager, population, attr):
    """Yield (final gid, value) for the local cells with a non-NaN value of ``attr``"""
    raw_gids = cell_manager.local_nodes.gids(raw_gids=True)
    offset = cell_manager.local_nodes.offset
    values = population.get_dynamics_attribute(attr, libsonata.Selection(raw_gids))
    for raw_gid, value in zip(raw_gids, values, strict=True):
        if np.isfinite(value):
            yield int(raw_gid) + offset, float(value)


def _set_g_pas(cell, value):
    for sec in cell.all:
        for seg in sec:
            seg.g_pas = value
