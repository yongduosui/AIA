"""Shared paths, configuration discovery and file integrity checks."""

import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as fd:
        for b in iter(lambda: fd.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


TASKS = {"motif-base": "MB", "motif-size": "MS", "molbbbp-scaffold": "BC", "molbbbp-size": "BS"}
ARCHES = {"gin": "GIN", "gcn": "GCN", "gcnii": "GCNII", "gat": "GAT"}
METHODS = {"erm": "ERM", "mixup": "Mix", "flag": "FLAG", "aia": "AIA"}


def cell_paths():
    return {
        f"{task}_{arch}_{method}": ROOT / "experiments" / folder / name / subdir
        for folder, task in TASKS.items()
        for name, arch in ARCHES.items()
        for subdir, method in METHODS.items()
    }


def config(path):
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    params = spec["parameters"]
    cell = "_".join(params[k] for k in ("task", "arch", "method"))
    require(cell == spec["cell"] and cell in cell_paths(), f"Invalid cell in {path}")
    expected = "accuracy" if cell.startswith("M") else "roc_auc"
    require(spec["metric"] == expected, cell + " metric")
    seeds = spec["seeds"]
    require(
        seeds and len(set(seeds)) == len(seeds) and all(type(seed) is int for seed in seeds),
        cell + " seeds",
    )
    require(0 <= params["after"] < params["epochs"], cell + " validation window")
    return spec


def config_index():
    for cell, directory in cell_paths().items():
        spec = config(directory / "config.yaml")
        require(
            cell == spec["cell"] and (directory / "run.sh").is_file(),
            f"Invalid directory {directory}",
        )
        yield cell, directory, spec
