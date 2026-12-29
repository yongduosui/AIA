"""Verify, evaluate or train one experiment with a single seed. New outputs always use a separate directory."""

from pathlib import Path
import argparse
import csv
import json
import sys
import zipfile
from project import ROOT, cell_paths, config, config_index


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="list matching experiments and seeds as CSV")
    p.add_argument("--cell", help="experiment ID, for example BS_GCN_ERM")
    p.add_argument("--config", type=Path)
    p.add_argument("--dataset", choices=("motif", "molbbbp"))
    p.add_argument("--domain", choices=("base", "size", "scaffold"))
    p.add_argument("--backbone", choices=("gin", "gcn", "gcnii", "gat"))
    p.add_argument("--method", choices=("erm", "mixup", "flag", "aia"))
    p.add_argument("--action", choices=("verify", "evaluate", "train", "smoke"), default="verify")
    p.add_argument(
        "--seed", type=int, help="seed for this run (default: first seed in config.yaml)"
    )
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="local weights for evaluation (default: best.pt from the matching run)",
    )
    p.add_argument("--records", type=Path, help="optional ZIP of run logs and predictions")
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    labels = [a.dataset, a.domain, a.backbone, a.method]
    if a.checkpoint and a.action != "evaluate":
        p.error("--checkpoint requires --action evaluate")
    if a.records and (a.action != "verify" or a.list):
        p.error("--records requires verification of a single configuration")
    if a.list:
        if a.config or a.cell or a.seed is not None or a.action != "verify":
            p.error("use --list with dataset, domain, backbone or method filters")
        writer = csv.writer(sys.stdout)
        writer.writerow(("cell", "path", "metric", "seeds"))
        hits = 0
        for cell, directory, spec in config_index():
            rel = directory.relative_to(ROOT).as_posix()
            _, task, arch, method = rel.split("/")
            fields = [*task.split("-"), arch, method]
            if all(not given or given == actual for given, actual in zip(labels, fields)):
                writer.writerow((cell, rel, spec["metric"], "|".join(map(str, spec["seeds"]))))
                hits += 1
        if not hits:
            p.error("no matching experiments")
        p.exit()
    if a.threads < 1:
        p.error("--threads must be positive")
    if a.cell:
        if a.config or any(labels):
            p.error("use --cell alone to identify an experiment")
        paths = cell_paths()
        if a.cell not in paths:
            p.error("unknown cell, see --list for valid IDs")
        a.config = paths[a.cell] / "config.yaml"
    elif a.config is not None:
        if any(labels):
            p.error("use either --config or the four labels")
    elif all(labels):
        a.config = (
            ROOT
            / "experiments"
            / (a.dataset + "-" + a.domain)
            / a.backbone
            / a.method
            / "config.yaml"
        )
    else:
        p.error("provide --cell, --config or all four labels, or use --list")
    if not a.config.is_file():
        p.error("no configuration at " + str(a.config))
    return a


def main():
    args = parse()
    spec = config(args.config)
    cell = spec["cell"]
    seed = args.seed
    if seed is None and not args.checkpoint:
        seed = spec["seeds"][0]
    if args.action == "verify":
        if seed not in spec["seeds"]:
            raise SystemExit(f"No saved run for seed {seed}. Available seeds {spec['seeds']}")
        if args.records or args.config.resolve() == cell_paths()[cell] / "config.yaml":
            from verify import check_records

            check_records(args.records, cell=cell, seed=seed, selected_spec=spec)
        else:
            print(f"{cell} configuration OK. Seeds {spec['seeds']}")
        return
    out = args.output.resolve() / cell / f"seed_{seed}"
    if args.action == "evaluate":
        checkpoint = args.checkpoint or out / "best.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"Missing {checkpoint}. Train this run or supply --checkpoint PATH.")
    archive = "GOODMotif.zip" if cell.startswith("M") else "bbbp.zip"
    if not (args.data / archive).is_file():
        raise SystemExit(f"Missing {args.data / archive}. Run scripts/download_data.py first.")
    sys.path.insert(0, str(ROOT))
    import torch
    from src import dataset, models
    from src.evaluate import evaluate, parameters
    from src.train import training

    torch.set_num_threads(args.threads)
    dataset.BASE = args.data.resolve()
    dataset.DEVICE = args.device
    c = parameters(spec)
    if args.action == "evaluate":
        from metrics import score, round2

        model = models.create(c, args.device)
        models.restore(c, model, torch.load(checkpoint, map_location="cpu", weights_only=True))
        _, pred, y = evaluate(model, c, dataset.load(c.task, "test"))
        value = score(c.task, y, pred)
        result = dict(cell=spec["cell"], seed=seed, replay_percent=float(round2(value)))
    else:
        if args.action == "train" and any(
            x in out.parents for x in [ROOT / "experiments", ROOT / "release_assets"]
        ):
            raise ValueError("Use a fresh output directory")
        if args.action == "train" and out.exists():
            raise SystemExit(f"Run already exists at {out}. Choose another --output.")
        result = training(spec, seed, out, args.device, smoke=args.action == "smoke")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
