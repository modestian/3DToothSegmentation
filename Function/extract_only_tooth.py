#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract teeth from aligned OBJ meshes using per-vertex JSON labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MESH_DIR = PROJECT_ROOT / "AlignedMeshes"
DEFAULT_JSON_DIR = PROJECT_ROOT / "ResultJson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Only Tooth"


def load_mesh(mesh_path):
    """Load a mesh without changing the vertex order used by the labels."""
    mesh = trimesh.load_mesh(
        str(mesh_path),
        process=False,
        maintain_order=True,
    )
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Cannot parse mesh as Trimesh: {}".format(type(mesh)))
    return mesh


def load_labels(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "labels" not in data:
        raise KeyError("JSON does not contain a 'labels' field")

    labels = np.asarray(data["labels"]).reshape(-1)
    if labels.size == 0:
        raise ValueError("The 'labels' field is empty")
    return labels


def select_tooth_faces(mesh, labels, background_labels, face_rule):
    if len(labels) != len(mesh.vertices):
        raise ValueError(
            "Label count ({}) does not match vertex count ({})".format(
                len(labels), len(mesh.vertices)
            )
        )

    is_tooth_vertex = ~np.isin(labels, list(background_labels))
    tooth_vertices_per_face = is_tooth_vertex[mesh.faces].sum(axis=1)

    required_vertices = {
        "any": 1,
        "majority": 2,
        "all": 3,
    }[face_rule]
    return tooth_vertices_per_face >= required_vertices


def extract_teeth(mesh_path, json_path, output_path, background_labels, face_rule):
    mesh = load_mesh(mesh_path)
    labels = load_labels(json_path)
    face_mask = select_tooth_faces(mesh, labels, background_labels, face_rule)

    if not np.any(face_mask):
        raise ValueError("No tooth faces were found")

    tooth_mesh = mesh.submesh([face_mask], append=True, repair=False)
    if not isinstance(tooth_mesh, trimesh.Trimesh) or tooth_mesh.faces.size == 0:
        raise ValueError("Extracted tooth mesh is empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tooth_mesh.export(str(output_path), file_type="stl")

    return {
        "input_vertices": len(mesh.vertices),
        "input_faces": len(mesh.faces),
        "output_vertices": len(tooth_mesh.vertices),
        "output_faces": len(tooth_mesh.faces),
    }


def find_pairs(mesh_dir, json_dir):
    """Match foo_results.json with foo.obj."""
    pairs = []
    for json_path in sorted(json_dir.glob("*_results.json")):
        mesh_stem = json_path.stem[:-len("_results")]
        mesh_path = mesh_dir / (mesh_stem + ".obj")
        if mesh_path.is_file():
            pairs.append((mesh_path, json_path))
        else:
            print("[SKIP] Matching OBJ not found for: {}".format(json_path.name))
    return pairs


def output_name_for(mesh_path):
    stem = mesh_path.stem
    if stem.endswith("_aligned"):
        stem = stem[:-len("_aligned")]
    return stem + "_only_tooth.stl"


def process_pair(mesh_path, json_path, output_dir, background_labels, face_rule, force):
    output_path = output_dir / output_name_for(mesh_path)

    if output_path.exists() and not force:
        newest_input = max(mesh_path.stat().st_mtime, json_path.stat().st_mtime)
        if output_path.stat().st_mtime >= newest_input:
            print("[SKIP] Up to date: {}".format(output_path.name))
            return True

    try:
        stats = extract_teeth(
            mesh_path=mesh_path,
            json_path=json_path,
            output_path=output_path,
            background_labels=background_labels,
            face_rule=face_rule,
        )
        print(
            "[OK] {} -> {} (faces: {} -> {})".format(
                mesh_path.name,
                output_path,
                stats["input_faces"],
                stats["output_faces"],
            )
        )
        return True
    except Exception as error:
        print("[ERROR] {}: {}".format(mesh_path.name, error))
        return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract tooth faces from aligned OBJ meshes and export STL files."
    )
    parser.add_argument(
        "--mesh",
        type=Path,
        help="Process one aligned OBJ file. Must be used with --json.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Prediction JSON corresponding to --mesh.",
    )
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR)
    parser.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--background-label",
        type=int,
        action="append",
        default=None,
        help="Label to exclude. May be repeated. Default: 0.",
    )
    parser.add_argument(
        "--face-rule",
        choices=("any", "majority", "all"),
        default="majority",
        help="Number of tooth-labeled vertices required per face. Default: majority.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite current outputs.")
    return parser.parse_args()


def main():
    args = parse_args()
    background_labels = set(args.background_label or [0])

    if bool(args.mesh) != bool(args.json):
        print("--mesh and --json must be provided together")
        return 2

    if args.mesh:
        pairs = [(args.mesh.resolve(), args.json.resolve())]
    else:
        pairs = find_pairs(args.mesh_dir.resolve(), args.json_dir.resolve())

    if not pairs:
        print(
            "No matching files found in {} and {}".format(
                args.mesh_dir.resolve(), args.json_dir.resolve()
            )
        )
        return 1

    output_dir = args.output_dir.resolve()
    succeeded = 0
    for mesh_path, json_path in pairs:
        if process_pair(
            mesh_path=mesh_path,
            json_path=json_path,
            output_dir=output_dir,
            background_labels=background_labels,
            face_rule=args.face_rule,
            force=args.force,
        ):
            succeeded += 1

    print("Finished: {}/{} succeeded".format(succeeded, len(pairs)))
    return 0 if succeeded == len(pairs) else 1


if __name__ == "__main__":
    sys.exit(main())
