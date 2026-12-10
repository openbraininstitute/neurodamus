"""Main module for handling and instantiating synaptical connections"""

import numpy as np

from .connection_manager import ConnectionManagerBase
from .core.configuration import ConfigurationError
from .gap_junction_node_corrections import apply_node_corrections
from .io.sonata_config import ConnectionTypes
from .io.synapse_reader import SonataReader, SynapseParameters


class GapJunctionConnParameters(SynapseParameters):
    """Glial-glial gap junction connection parameters.

    This class overrides the `_fields` attribute from the base `SynapseParameters`
    class to define a specific set of parameters relevant for gap junctions.

    The `_optional` and `_reserved` dictionaries are inherited from the base class
    and apply unchanged.

    Note:
        - Only the `_fields` dictionary is overridden.
        - The dtype construction and utility methods are reused as-is.
    """

    # Attribute names of synapse parameters, consistent with the normal synapses
    _fields = {
        "sgid": np.int64,
        "isec": np.int64,
        "offset": np.float64,
        "weight": np.float64,
        "efferent_junction_id": np.int64,
        "afferent_junction_id": np.int64,
        "ipt": np.float64,
        "location": np.float64,
    }


class GapJunctionSynapseReader(SonataReader):
    Parameters = GapJunctionConnParameters
    parameter_mapping = {
        "weight": "conductance",
    }
    # "isec", "ipt", "offset" are custom parameters as in base class


class GapJunctionManager(ConnectionManagerBase):
    """The GapJunctionManager is similar to the SynapseRuleManager. It will
    open dedicated connectivity files which will have the locations and
    conductance strengths of gap junctions detected in the circuit.
    The user will have the capacity to scale the conductance weights.
    """

    CONNECTIONS_TYPE = ConnectionTypes.GapJunction
    SynapseReader = GapJunctionSynapseReader

    def __init__(self, gj_conf, target_manager, cell_manager, src_cell_manager=None, **kw):
        """Initialize GapJunctionManager, opening the specified GJ
        connectivity file.

        Args:
            gj_conf: The gaps junctions configuration block / dict
            target_manager: The TargetManager which will be used to query
                targets and translate locations to points
            cell_manager: The cell manager of the target population
            src_cell_manager: The cell manager of the source population
        """
        if cell_manager.circuit_target is None:
            raise ConfigurationError(
                "No circuit target. Required when initializing GapJunctionManager"
            )
        if "Path" not in gj_conf:
            raise ConfigurationError("Missing GapJunction 'Path' configuration")

        super().__init__(gj_conf, target_manager, cell_manager, src_cell_manager, **kw)
        self._src_target_filter = target_manager.get_target(
            cell_manager.circuit_target, src_cell_manager.population_name
        )
        self.holding_ic_per_gid = None

    def create_connections(self, *_, **_kw):
        """Gap Junctions dont use connection blocks, connect all belonging to target"""
        self.connect_all()

    def configure_connections(self, conn_conf):
        """Gap Junctions dont configure_connections"""

    def finalize(self, *_, **_kw):
        super().finalize(conn_type="Gap-Junctions")
        # Node corrections apply only to gap junctions of a population with itself
        src = self._src_cell_manager
        if not src.is_virtual and src.population_name == self.cell_manager.population_name:
            node_holding_ic = apply_node_corrections(self.cell_manager)
            if node_holding_ic:
                self.holding_ic_per_gid = node_holding_ic

    @staticmethod
    def _finalize_conns(_final_tgid, conns, *_, **_kw):
        for conn in reversed(conns):
            conn.finalize_gap_junctions()
        return len(conns)
