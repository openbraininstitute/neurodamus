#!/bin/env python3

"""Write gap junction corrections into a SONATA nodes file.

Sets /nodes/<population>/0/dynamics_params/gj_g_pas and gj_holding_current (float32, NaN for
cells without a correction), which neurodamus applies when the population's electrical edges
onto itself are instantiated.

Source: calibration files of the original procedure (Oren Amsalem):
  g_pas_passive.hdf5    g_pas/<gjc>/a<id>/<segment>[iteration]  (last iteration is used)
  holding_per_gid.hdf5  holding_per_gid/<gjc>/a<id>
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

COLUMNS = ("gj_g_pas", "gj_holding_current")


def read_legacy(g_pas_file, holding_file, gjc):
    """Return {id: g_pas} and {id: holding current} from the legacy calibration files."""
    g_pas = {}
    with h5py.File(g_pas_file, "r") as f:
        for key, cell in f[f"g_pas/{gjc}"].items():
            values = {float(np.atleast_1d(segment[()])[-1]) for segment in cell.values()}
            if len(values) != 1:
                raise ValueError(f"{key}: g_pas differs between segments")
            g_pas[int(key[1:])] = values.pop()
    with h5py.File(holding_file, "r") as f:
        holding = {int(key[1:]): float(ds[()]) for key, ds in f[f"holding_per_gid/{gjc}"].items()}
    return g_pas, holding


def to_columns(values_by_id, n_nodes, key_offset=0, id_mapping=None):
    """Turn {key: value} into a float32 array over the population, NaN where missing."""
    column = np.full(n_nodes, np.nan, dtype=np.float32)
    for key, value in values_by_id.items():
        node_id = key - key_offset
        if id_mapping is not None:
            node_id = id_mapping[node_id]
        if not 0 <= node_id < n_nodes:
            raise ValueError(f"key {key}: node id {node_id} not in the population")
        column[node_id] = value
    return column


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", choices=("legacy",), help="the legacy calibration files")
    parser.add_argument("nodes_file")
    parser.add_argument("population")
    parser.add_argument("--g-pas", required=True, help="g_pas_passive.hdf5")
    parser.add_argument("--holding", required=True, help="holding_per_gid.hdf5")
    parser.add_argument("--gjc", default="0.2", help="gap junction conductance group")
    parser.add_argument(
        "--key-offset",
        type=int,
        default=0,
        help="subtracted from the a<id> keys (1 if they are 1-based)",
    )
    parser.add_argument(
        "--id-mapping",
        help="id_mapping.json of an extracted circuit, if the keys are "
        "ids of the circuit it was extracted from (original_id -> new_id)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing columns")
    parser.add_argument("--dry-run", action="store_true", help="report, but don't write")
    args = parser.parse_args()

    with h5py.File(args.nodes_file, "r") as f:
        n_nodes = len(f[f"nodes/{args.population}/node_type_id"])

    g_pas, holding = read_legacy(args.g_pas, args.holding, args.gjc)
    mapping = None
    if args.id_mapping:
        entry = json.loads(Path(args.id_mapping).read_text(encoding="utf-8"))[args.population]
        mapping = dict(zip(entry["original_id"], entry["new_id"], strict=True))
    columns = {
        "gj_g_pas": to_columns(g_pas, n_nodes, args.key_offset, mapping),
        "gj_holding_current": to_columns(holding, n_nodes, args.key_offset, mapping),
    }

    for name, column in columns.items():
        n_set = int(np.isfinite(column).sum())
        summary = f"{name}: {n_set} of {n_nodes} cells"
        if n_set:
            summary += f", values {np.nanmin(column):.4g} to {np.nanmax(column):.4g}"
        print(summary)
    if args.dry_run:
        return

    with h5py.File(args.nodes_file, "r+") as f:
        params = f[f"nodes/{args.population}/0"].require_group("dynamics_params")
        existing = [name for name in columns if name in params]
        if existing and not args.force:
            raise SystemExit(f"{existing} already exist in {args.nodes_file}; use --force")
        for name, column in columns.items():
            if name in params:
                del params[name]
            params.create_dataset(name, data=column)
    print(f"wrote {list(columns)} to {args.nodes_file}")


if __name__ == "__main__":
    main()
