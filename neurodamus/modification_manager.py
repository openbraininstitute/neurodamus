# Copyright 2005-2024 Blue Brain Project, EPFL. All rights reserved.
# Copyright 2025-2026 Open Brain Institute. All rights reserved.
"""Implements applying modifications that mimic experimental manipulations

New Modification classes must be registered, using the appropriate decorator.
Also, when instantiated by the framework, __init__ is passed three arguments
(1) target (2) mod_info: dict (3) cell_manager. Example

>>> @ModificationManager.register_type
>>> class TTX:
>>>
>>> def __init__(self, target, mod_info: dict, cell_manager):
>>>     tpoints = target.get_point_list(cell_manager, section_type, compartment_type)
>>>     for point in tpoints:
>>>         for sec_id, sc in enumerate(point.sclst):
>>>             if not sc.exists():
>>>                 continue
>>>             sec = sc.sec

"""

import ast
import logging
import operator
from collections.abc import Generator

import libsonata

from .cell_distributor import _CellManager
from .core import NeuronWrapper as Nd
from .core.configuration import ConfigurationError
from .core.nodeset import PopulationNodes
from .metype import BaseCell
from .target_manager import NodesetTarget, TargetSpec
from .utils.logging import log_verbose


class ModificationManager:
    """A manager for circuit Modifications.
    Overrides HOC manager, as the only Modification there (TTX) is outdated.
    """

    _mod_types = {}  # modification handled in Python

    def __init__(self, target_manager):
        self._target_manager = target_manager
        self._modifications = []

    def interpret(self, mod_info):
        """Interpret a modification entry and apply it to the corresponding target."""
        mod_t = self._mod_types.get(mod_info.type)

        if not mod_t:
            raise ConfigurationError(f"Unknown Modification {mod_info.type}")

        if mod_info.type.name == "compartment_set":
            target_spec = TargetSpec(mod_info.compartment_set, None)
            target = self._target_manager.get_compartment_set(target_spec.name)
        else:
            target_spec = TargetSpec(mod_info.node_set, None)
            target = self._target_manager.get_target(target_spec)

        logging.info(" * [MOD] %s: %s -> %s", mod_info.name, mod_info.type.name, target_spec)

        cell_manager = self._target_manager._cell_manager
        mod = mod_t(target, mod_info, cell_manager)
        self._modifications.append(mod)

    @classmethod
    def register_type(cls, mod_class):
        """Register a modification class by its MOD_TYPE."""
        cls._mod_types[mod_class.MOD_TYPE] = mod_class
        return mod_class


@ModificationManager.register_type
class TTXModification:
    """Applies sodium channel block to all sections of the cells in the given target

    Uses TTXDynamicsSwitch as in BGLibPy. Overrides HOC version, which is outdated
    """

    MOD_TYPE = libsonata.SimulationConfig.ModificationBase.ModificationType.ttx

    def __init__(self, target, mod_info: libsonata.SimulationConfig.ModificationTTX, cell_manager):
        tpoints = target.get_point_list(
            cell_manager,
            section_type=libsonata.SimulationConfig.Report.Sections.all,
            compartment_type=libsonata.SimulationConfig.Report.Compartments.all,
        )

        # insert and activate TTX mechanism in all sections of each cell in target
        for tpoint_list in tpoints:
            for sc in tpoint_list.sclst:
                if not sc.exists():  # skip sections not on this split
                    continue
                sec = sc.sec
                if not Nd.ismembrane("TTXDynamicsSwitch", sec=sec):
                    sec.insert("TTXDynamicsSwitch")
                sec.ttxo_level_TTXDynamicsSwitch = 1.0


@ModificationManager.register_type
class ConfigureAllSectionsModification:
    """Perform one or more assignments involving section attributes,
    for all sections that have all the referenced attributes.

    Use case is modifying mechanism variables from config.
    """

    MOD_TYPE = libsonata.SimulationConfig.ModificationBase.ModificationType.configure_all_sections

    def __init__(
        self,
        target,
        mod_info: libsonata.SimulationConfig.ModificationConfigureAllSections,
        cell_manager,
    ):
        config, config_attrs = self.parse_section_config(mod_info.section_configure)
        tpoints = target.get_point_list(
            cell_manager,
            section_type=libsonata.SimulationConfig.Report.Sections.all,
            compartment_type=libsonata.SimulationConfig.Report.Compartments.all,
        )

        napply = 0  # number of sections where config applies
        # change mechanism variable in all sections that have it
        for tpoint_list in tpoints:
            for _, sc in enumerate(tpoint_list.sclst):
                if not sc.exists():  # skip sections not on this split
                    continue
                sec = sc.sec
                if all(hasattr(sec, x) for x in config_attrs):  # if has all attributes
                    # unsafe but sanitized
                    exec(config, {"__builtins__": None}, {"sec": sec})  # ruff: ignore[exec-builtin]
                    napply += 1

        log_verbose(f"Applied to {napply} sections")

        if napply == 0:
            logging.warning(
                "configure_all_sections applied to zero sections, "
                "please check its section_configure for possible mistakes"
            )

    def parse_section_config(self, config):
        config = config.replace("%s.", "__sec_wildcard__.")  # wildcard to placeholder
        all_attrs = self.AttributeCollector()
        tree = ast.parse(config)
        for elem in tree.body:  # for each semicolon-separated statement
            # check assignment targets
            for tgt in self.assignment_targets(elem):
                # must be single assignment of a __sec_wildcard__ attribute
                if not isinstance(tgt, ast.Attribute) or tgt.value.id != "__sec_wildcard__":
                    raise ConfigurationError(
                        "section_configure only supports single assignments "
                        "of attributes of the section wildcard %s"
                    )
            all_attrs.visit(elem)  # collect attributes in assignment
        config = config.replace("__sec_wildcard__.", "sec.")  # placeholder to section variable

        return config, all_attrs.attrs

    class AttributeCollector(ast.NodeVisitor):
        """Node visitor collecting all attribute names in a set"""

        attrs = set()

        def visit_Attribute(self, node):
            self.attrs.add(node.attr)

    @staticmethod
    def assignment_targets(node):
        if isinstance(node, ast.Assign):
            return node.targets
        if isinstance(node, ast.AugAssign):
            return [node.target]
        raise ConfigurationError(
            "section_configure must consist of one or more semicolon-separated assignments"
        )


class BaseASTModification:
    """Common AST parsing helpers for assignment-based modification configuration."""

    AUG_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    @staticmethod
    def parse_assignments(config: str) -> Generator[tuple[ast.stmt, ast.expr], None, None]:
        """Parse a config string into individual assignment statements and their targets."""
        tree = ast.parse(config)
        for stmt in tree.body:
            targets = BaseASTModification.assignment_targets(stmt)

            if len(targets) != 1:
                raise ConfigurationError(
                    "Only single-target assignments are supported in section_configure"
                )

            yield stmt, targets[0]

    @staticmethod
    def assignment_targets(node: ast.stmt) -> list[ast.expr]:
        """Extract assignment targets from an AST Assign or AugAssign node."""
        if isinstance(node, ast.Assign):
            return node.targets
        if isinstance(node, ast.AugAssign):
            return [node.target]
        raise ConfigurationError("section_configure must contain assignments only")

    @staticmethod
    def evaluate_numeric_rhs(node: ast.expr) -> float:
        """Safely convert numeric right-hand side."""
        # Positive constants
        if isinstance(node, ast.Constant):
            return float(node.value)

        # Negative constants
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
        ):
            return -float(node.operand.value)

        raise ConfigurationError("Only numeric constants are allowed in section_configure")

    @staticmethod
    def apply_parsed_assignments(
        obj, parsed: list[tuple[ast.stmt, str, float]], all_attrs: set[str]
    ) -> bool:
        """Apply a list of parsed assignments to an object (section or segment).

        Only applies if the object possesses all referenced attributes.

        Args:
            obj: The NEURON section or segment to modify.
            parsed: List of (stmt, attr_name, rhs_value) tuples from the first pass.
            all_attrs: Set of all attribute names referenced across all assignments.

        Returns:
            True if the assignments were applied, False if the object was skipped.
        """
        if not all(hasattr(obj, attr) for attr in all_attrs):
            return False

        for stmt, attr_name, rhs_value in parsed:
            new_value = rhs_value

            if isinstance(stmt, ast.AugAssign):
                current = getattr(obj, attr_name)
                op_type = type(stmt.op)

                if op_type not in BaseASTModification.AUG_OPS:
                    raise ConfigurationError(f"Unsupported operator {op_type}")

                new_value = BaseASTModification.AUG_OPS[op_type](current, rhs_value)

            setattr(obj, attr_name, new_value)

        return True


@ModificationManager.register_type
class SectionListModification(BaseASTModification):
    """Perform one or more assignments involving section attributes,
    for the sections in the list that have all the referenced attributes.

    Accepted syntax is of the style "apical.gbar_NaTg = 0; apical.cm = 1",
    with semi-colon-separated assignments. All statements must use the same
    section type.

    Use case is modifying mechanism variables from config.
    """

    MOD_TYPE = libsonata.SimulationConfig.ModificationBase.ModificationType.section_list

    def __init__(
        self,
        target: NodesetTarget,
        mod_info: libsonata.SimulationConfig.ModificationSectionList,
        cell_manager: _CellManager,
    ):
        napply = self.apply_config(target, mod_info.section_configure, cell_manager)

        log_verbose(f"Applied to {napply} sections")

        if napply == 0:
            logging.warning(
                "section_list applied to zero sections. Check section_configure for mistakes."
            )

    def apply_config(self, target: NodesetTarget, config: str, cell_manager: _CellManager) -> int:
        """Parse and apply section_list modifications, returns the number of sections modified."""
        # First pass: parse all assignments, validate syntax, and collect all referenced attributes
        parsed = []
        all_attrs = set()
        common_sec_type = None

        for stmt, lhs in self.parse_assignments(config):
            if not isinstance(lhs, ast.Attribute):
                raise ConfigurationError(
                    "section_list modification must use syntax like apical.gbar = 0"
                )

            if not isinstance(lhs.value, ast.Name):
                raise ConfigurationError("Invalid syntax for section type")

            sec_list = lhs.value.id
            attr_name = lhs.attr
            # Validate: accept sec_list names and "all"
            valid_sec_lists = [sl for _, sl in BaseCell.SECTION_TYPES]
            if sec_list != "all" and sec_list not in valid_sec_lists:
                allowed = ", ".join(["all", *valid_sec_lists])
                raise ConfigurationError(
                    f"Unknown section list: {sec_list}. Allowed types are: {allowed}"
                )

            # Enforce all statements use the same section type
            if common_sec_type is None:
                common_sec_type = sec_list
            elif sec_list != common_sec_type:
                raise ConfigurationError(
                    f"All statements in a section_list modification must use the same "
                    f"section type. Found '{sec_list}' but expected '{common_sec_type}'."
                )

            rhs_value = self.evaluate_numeric_rhs(stmt.value)
            all_attrs.add(attr_name)
            parsed.append((stmt, attr_name, rhs_value))

        # Second pass: apply only to sections that have ALL referenced attributes
        napply = 0
        for gid in target.get_local_gids():
            cell = cell_manager.get_cellref(gid)
            for sec in getattr(cell, common_sec_type, []):
                if self.apply_parsed_assignments(sec, parsed, all_attrs):
                    napply += 1

        return napply


@ModificationManager.register_type
class SectionModification(BaseASTModification):
    """Perform one or more assignments involving section attributes,
    for the given section with all the referenced attributes.

    Accepted syntax is of the style "apic[10].gbar_KTst = 0; apic[10].gbar_NaTg = 0",
    with semi-colon-separated assignments. All statements must reference the same
    specific section (same type and index).

    Use case is modifying mechanism variables from config.
    """

    MOD_TYPE = libsonata.SimulationConfig.ModificationBase.ModificationType.section

    def __init__(
        self,
        target: NodesetTarget,
        mod_info: libsonata.SimulationConfig.ModificationSection,
        cell_manager: _CellManager,
    ):
        napply = self.apply_config(target, mod_info.section_configure, cell_manager)

        log_verbose(f"Applied to {napply} sections")

        if napply == 0:
            logging.warning(
                "section applied to zero sections. Check section_configure for mistakes."
            )

    def apply_config(
        self,
        target: NodesetTarget,
        config: str,
        cell_manager: _CellManager,
    ) -> int:
        """Parse and apply section modifications, returns the number of sections modified."""
        # First pass: parse all assignments, validate syntax, and collect all referenced attributes
        parsed = []
        all_attrs = set()
        common_sec_type = None
        common_idx = None

        for stmt, lhs in self.parse_assignments(config):
            self.section_sanity_checks(lhs)
            sub = lhs.value
            sec_type = sub.value.id
            # Validate sec_type against known types
            valid_sec_types = [st for st, _ in BaseCell.SECTION_TYPES]
            if sec_type not in valid_sec_types:
                allowed = ", ".join(valid_sec_types)
                raise ConfigurationError(
                    f"Unknown section type: {sec_type}. Allowed types are: {allowed}"
                )
            idx = sub.slice.value
            attr_name = lhs.attr
            rhs_value = self.evaluate_numeric_rhs(stmt.value)

            # Enforce all statements reference the same section
            if common_sec_type is None:
                common_sec_type = sec_type
                common_idx = idx
            elif sec_type != common_sec_type or idx != common_idx:
                raise ConfigurationError(
                    f"All statements in a section modification must reference the same "
                    f"section. Found '{sec_type}[{idx}]' but expected "
                    f"'{common_sec_type}[{common_idx}]'."
                )

            all_attrs.add(attr_name)
            parsed.append((stmt, attr_name, rhs_value))

        # Second pass: apply only to sections that have ALL referenced attributes
        napply = 0
        for gid in target.get_local_gids():
            cell = cell_manager.get_cellref(gid)
            secs = getattr(cell, common_sec_type, None)
            if secs is None or common_idx >= len(secs):
                continue
            sec = secs[common_idx]
            if self.apply_parsed_assignments(sec, parsed, all_attrs):
                napply += 1

        return napply

    @staticmethod
    def section_sanity_checks(
        lhs: ast.expr,
    ) -> None:
        """Validate that the LHS of an assignment uses correct indexed section syntax."""
        if not isinstance(lhs, ast.Attribute):
            raise ConfigurationError("section modification must use syntax like soma[0].gnabar = 0")

        if not isinstance(lhs.value, ast.Subscript):
            raise ConfigurationError("Section must be indexed")

        sub = lhs.value

        if not isinstance(sub.value, ast.Name):
            raise ConfigurationError("Invalid syntax for section type")

        if not isinstance(sub.slice, ast.Constant):
            raise ConfigurationError("Section index must be constant")


@ModificationManager.register_type
class CompartmentSetModification(BaseASTModification):
    """Perform one or more assignments involving compartment attributes,
    for the given compartments with all the referenced attributes.


    Accepted syntax is of the style "gbar_Ca_HVA2 = 1.5; gbar_NaTg = 0",
    with semi-colon-separated assignments.

    Use case is modifying mechanism variables from config.
    """

    MOD_TYPE = libsonata.SimulationConfig.ModificationBase.ModificationType.compartment_set

    def __init__(
        self,
        target: libsonata.CompartmentSet,
        mod_info: libsonata.SimulationConfig.ModificationCompartmentSet,
        cell_manager: _CellManager,
    ):
        napply = self.apply_config(target, mod_info.section_configure, cell_manager)

        log_verbose(f"Applied to {napply} segments")

        if napply == 0:
            logging.warning(
                "compartment_set applied to zero segments. Check section_configure for mistakes."
            )

    def apply_config(
        self,
        target: libsonata.CompartmentSet,
        config: str,
        cell_manager: _CellManager,
    ) -> int:
        """Parse and apply compartment_set modif, returns the number of segments modified."""
        # First pass: parse all assignments, validate syntax, and collect all referenced attributes
        parsed = []
        all_attrs = set()

        for stmt, lhs in self.parse_assignments(config):
            if not isinstance(lhs, ast.Name):
                raise ConfigurationError(
                    "compartment_set modification must target variables like 'gnabar_hh'"
                )

            comp_attr = lhs.id
            rhs_value = self.evaluate_numeric_rhs(stmt.value)
            all_attrs.add(comp_attr)
            parsed.append((stmt, comp_attr, rhs_value))

        # Second pass: apply only to segments that have ALL referenced attributes
        napply = 0
        population = PopulationNodes.get(target.population)
        if population is None:
            raise ConfigurationError(
                f"Unknown compartment set population: {target.population}. "
                f"Known populations: {', '.join(p.name for p in PopulationNodes.all())}"
            )
        local_gids = set(cell_manager.get_final_gids())

        for cl in target.filtered_iter(target.node_ids()):
            gid = population.offset + cl.node_id  # node ids are raw, local gids offset
            if cl.node_id > population.max_gid or gid not in local_gids:
                continue  # not local, or past the population's ids (into the next one's)
            cell = cell_manager.get_cell(gid)
            sec = cell.get_sec(cl.section_id)
            seg = sec(cl.offset)

            if self.apply_parsed_assignments(seg, parsed, all_attrs):
                napply += 1

        return napply
