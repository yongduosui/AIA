"""Check the project and optionally build a source ZIP from code and configured runs."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from project import ROOT, cell_paths, digest, require
from verify import check_records, record_members, verify_configs

ASSETS = ROOT / "release_assets"
SOURCE = "table6_source.zip"


def source_paths():
    # Only ship project files. Local datasets, training outputs and credentials stay out.
    paths = {
        ".gitattributes",
        ".gitignore",
        ".github/workflows/check.yml",
        "LICENSE",
        "README.md",
        "environment.yml",
        "requirements.txt",
        "requirements-check.txt",
        "src/mol_splits.json",
    }
    for pattern in ("scripts/*.py", "src/*.py", "src/implementations/*.py", "tests/test_*.py"):
        paths.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    for directory in cell_paths().values():
        for name in ("config.yaml", "run.sh"):
            paths.add((directory / name).relative_to(ROOT).as_posix())
    paths.update(record_members())
    for name in paths:
        path = ROOT / name
        require(path.resolve() == path and path.is_file(), f"Missing or linked project file {name}")
    return paths


def check_git(paths):
    raw = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=ROOT)
    tracked = {name.decode("utf-8") for name in raw.split(b"\0") if name}
    require(
        paths == tracked,
        f"Missing from Git {sorted(paths - tracked)}\nUnexpected in Git {sorted(tracked - paths)}",
    )
    print(f"All {len(paths)} project files match the Git index.")


def pack(dst, files):
    with ZipFile(dst, "w") as output:
        for rel in sorted(files):
            info = ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if rel.endswith(".sh") else 0o100644) << 16
            output.writestr(
                info, (ROOT / rel).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6
            )


def compare_zip(path, files):
    with ZipFile(path) as archive:
        require(sorted(archive.namelist()) == sorted(files), f"Unexpected members in {path.name}")
        for name in files:
            require(archive.read(name) == (ROOT / name).read_bytes(), f"Outdated ZIP member {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-git", action="store_true", help="compare project paths with Git")
    group.add_argument("--build", action="store_true", help="rebuild the source ZIP")
    args = parser.parse_args()
    files = source_paths()
    if args.check_git:
        check_git(files)
        return
    verify_configs()
    check_records()
    path = ASSETS / SOURCE
    if args.build:
        ASSETS.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ASSETS) as tmp:
            archive = Path(tmp) / SOURCE
            pack(archive, files)
            compare_zip(archive, files)
            archive.replace(path)
    elif path.exists():
        compare_zip(path, files)
    else:
        return
    print(f"Verified {len(files)} source ZIP members in {SOURCE}.")
    print(digest(path), SOURCE)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
