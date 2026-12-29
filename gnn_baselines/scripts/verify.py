"""Check experiment configurations, logs and predictions."""

import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from metrics import score, round2, validation_record
from project import ROOT, cell_paths, config_index, config, read, require


def log_event(archive, name, spec, seed):
    events = [json.loads(line) for line in archive.read(name).splitlines()]
    params = spec["parameters"]
    require(len(events) == params["epochs"] + 2, f"{name} epoch count")
    header, history, test = events[0], events[1:-1], events[-1]
    require(
        header["event"] == "run" and header["cell"] == spec["cell"] and header["seed"] == seed,
        f"{name} run header",
    )
    require(test["event"] == "test" and test["seed"] == seed, f"{name} test record")
    for i, item in enumerate(history, 1):
        require(
            item["epoch"] == i and abs(validation_record(item) - item["validation_percent"]) < 1e-8,
            f"{name} epoch {i}",
        )
    best = max(history[params["after"] :], key=validation_record)
    require(
        best["epoch"] == test["selected_epoch"] and validation_record(best) == test["validation"],
        f"{name} validation checkpoint",
    )
    return test


def record_members():
    members = set()
    for cell, directory, spec in config_index():
        base = directory.relative_to(ROOT).as_posix()
        for seed in spec["seeds"]:
            members.add(f"{base}/logs/seed_{seed}.jsonl")
            members.add(f"{base}/predictions/seed_{seed}.npz")
    return members


def verify_archive(archive):
    """Check the embedded index of a standalone records ZIP, if supplied."""
    members = record_members() | {"README.md", "SHA256SUMS"}
    require(
        sorted(archive.namelist()) == sorted(members),
        "Run archive members differ from configuration set",
    )
    checks = archive.read("SHA256SUMS").decode("utf-8").splitlines()
    expected = {k: h for h, k in (line.split("  ", 1) for line in checks)}
    require(
        set(expected) == members - {"SHA256SUMS"} and len(expected) == len(checks), "Archive index"
    )
    for name, sha in expected.items():
        require(
            hashlib.sha256(archive.read(name)).hexdigest() == sha, f"Checksum mismatch for {name}"
        )


class LocalRecords:
    def read(self, name):
        return (ROOT / name).read_bytes()


@contextmanager
def open_records(path=None):
    """Use the files beside the launchers unless an external ZIP is requested."""
    if path is None:
        yield LocalRecords()
    else:
        with ZipFile(path) as archive:
            verify_archive(archive)
            yield archive


def check_local_paths():
    expected = record_members()
    actual = {
        f.relative_to(ROOT).as_posix()
        for folder, ext in (("logs", "jsonl"), ("predictions", "npz"))
        for f in (ROOT / "experiments").glob(f"*/*/*/{folder}/*.{ext}")
    }
    require(
        actual == expected,
        f"Missing run files {sorted(expected-actual)}\nUnexpected run files {sorted(actual-expected)}",
    )


def check_records(path=None, *, cell=None, seed=None, selected_spec=None):
    splits = read(ROOT / "src/mol_splits.json")
    seen = {}
    count = 0
    if cell is None and path is None:
        check_local_paths()
    with open_records(path) as archive:
        for key, directory in cell_paths().items():
            if cell is not None and cell != key:
                continue
            spec = selected_spec or config(directory / "config.yaml")
            task = key.split("_")[0]
            expected_ids = np.arange(3000) if task.startswith("M") else splits[task]["test"]
            base = directory.relative_to(ROOT).as_posix()
            for number in spec["seeds"]:
                if seed is not None and seed != number:
                    continue
                event = log_event(archive, f"{base}/logs/seed_{number}.jsonl", spec, number)
                name = f"{base}/predictions/seed_{number}.npz"
                with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
                    require(
                        set(data.files) == {"sample_ids", "labels", "logits"}
                        and np.array_equal(data["sample_ids"], expected_ids),
                        name + " indices",
                    )
                    labels = data["labels"]
                    require(np.array_equal(seen.setdefault(task, labels), labels), name + " labels")
                    value = round2(score(task, labels, data["logits"]))
                require(value == Decimal(str(event["test_percent"])), name + " score")
                count += 1
    require(count > 0, "No matching runs")
    if cell is not None and seed is not None:
        metric = "accuracy" if cell.startswith("M") else "ROC-AUC"
        print(f"{cell} seed {seed} | saved test {metric} {value:.2f}% | log and predictions match")
    else:
        print(f"Verified {count} log and prediction pair(s).")


def verify_configs():
    configs = list(config_index())
    paths = {d / "config.yaml" for _, d, _ in configs}
    require(
        paths == set((ROOT / "experiments").glob("*/*/*/config.yaml")), "Unexpected configurations"
    )
    print(f"Checked {len(configs)} configurations and their launchers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", type=Path, help="optional external run ZIP instead of the bundled files"
    )
    args = parser.parse_args()
    try:
        verify_configs()
        check_records(args.records)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
