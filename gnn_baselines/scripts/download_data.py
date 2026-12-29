"""Install the two reference archives from a local directory or the upstream hosts."""

from pathlib import Path
import argparse
import shutil
import sys
import tempfile
from urllib.request import urlopen
from project import ROOT, digest

archives = {
    "GOODMotif.zip": (
        "https://drive.google.com/uc?id=15YRuZG6wI4HF7QgrLI52POKjuObsOyvb",
        "d2d60c6f96c7671d3fb26458fe0934167b3d69b0237d909643d544ae8c99810f",
    ),
    "bbbp.zip": (
        "https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/bbbp.zip",
        "3efe483a096269cdd81e2a55028d92149a8dfc8262a287e71c929e723d75f13c",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-dir", type=Path, help="copy from here instead of downloading")
    p.add_argument("--output", type=Path, default=ROOT / "data")
    p.add_argument(
        "--dataset", choices=("motif", "molbbbp"), help="default downloads both archives"
    )
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output) as td:
        for name, (url, h) in archives.items():
            if (
                args.dataset
                and name != {"motif": "GOODMotif.zip", "molbbbp": "bbbp.zip"}[args.dataset]
            ):
                continue
            out = args.output / name
            tmp = Path(td) / name
            if out.exists():
                if digest(out) != h:
                    raise ValueError(f"Unexpected existing file {out}")
            else:
                if args.from_dir:
                    shutil.copyfile(args.from_dir / name, tmp)
                elif name == "GOODMotif.zip":
                    import gdown

                    gdown.download(url, str(tmp), quiet=False)
                else:
                    with urlopen(url, timeout=90) as resp, tmp.open("xb") as stream:
                        shutil.copyfileobj(resp, stream)
                if not tmp.exists() or digest(tmp) != h:
                    raise ValueError(f"Archive unavailable or digest mismatch for {name}")
                tmp.replace(out)
            print(name, "verified")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
