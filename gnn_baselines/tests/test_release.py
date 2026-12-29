"""Fast checks using the verification dependencies only."""

import csv
from decimal import Decimal
import io
import zipfile
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release
import project as vr
from metrics import score, round2
from verify import log_event, record_members, check_local_paths, check_records


class TestMetrics(unittest.TestCase):
    def test_round_half_up(self):
        self.assertEqual(round2("1.005"), Decimal("1.01"))

    def test_checkpoint_window(self):
        conf = {"cell": "test", "parameters": {"epochs": 3, "after": 1}}
        header = {"event": "run", "seed": 7, "cell": "test"}
        rows = [header] + [
            dict(epoch=i + 1, validation=v, validation_percent=v)
            for i, v in enumerate([90, 75, 75])
        ]
        rows.append(dict(event="test", seed=7, selected_epoch=2, validation=75))
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            z.writestr("log", "\n".join(map(json.dumps, rows)))
            self.assertEqual(log_event(z, "log", conf, 7)["selected_epoch"], 2)
            rows[-1]["selected_epoch"] = 3
            z.writestr("bad", "\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "validation checkpoint"):
                log_event(z, "bad", conf, 7)

    def test_binary_ties(self):
        labels = np.array([1, 0, 0])
        self.assertEqual(score("BS", labels, np.array([2.0, 2.0, 1.0])), Decimal(75))

    def test_invalid_prediction_shapes(self):
        with self.assertRaises(ValueError):
            score("MB", np.zeros((3000, 1)), np.ones((3000, 3)))
        with self.assertRaises(ValueError):
            score("BS", np.array([0, 1]), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            score("BC", np.array([0, 1]), np.array([0, np.nan]))


class TestSource(unittest.TestCase):
    def test_local_evaluation_requires_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run(
                [
                    sys.executable,
                    ROOT / "scripts/reproduce.py",
                    "--cell",
                    "BS_GCN_ERM",
                    "--action",
                    "evaluate",
                    "--output",
                    tmp,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("seed_671101/best.pt", run.stderr.replace("\\", "/"))
            self.assertIn("--checkpoint", run.stderr)

    def test_flag_notice(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Copyright (c) 2020 Kezhi Kong", text)
        self.assertIn("MIT License", text)

    def test_deterministic_zip_and_stale_member(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(release, "ROOT", Path(tmp)):
            root = Path(tmp)
            source = root / "x"
            source.write_text("first")
            files = {"x"}
            for name in ["a.zip", "b.zip"]:
                release.pack(root / name, files)
            self.assertEqual(vr.digest(root / "a.zip"), vr.digest(root / "b.zip"))
            release.compare_zip(root / "a.zip", files)
            source.write_text("second")
            with self.assertRaisesRegex(ValueError, "Outdated ZIP member"):
                release.compare_zip(root / "a.zip", files)

    def test_links_and_experiment_paths(self):
        paths = release.source_paths()
        for path in paths:
            if not path.endswith(".md"):
                continue
            for target in re.findall(r"\]\(([^)]+)\)", (ROOT / path).read_text(encoding="utf-8")):
                if target.startswith(("https://", "http://", "#")):
                    continue
                file = ((ROOT / path).parent / target.split("#")[0]).resolve()
                rel = file.relative_to(ROOT).as_posix()
                self.assertTrue(
                    rel in paths or any(x.startswith(rel + "/") for x in paths), (path, target)
                )
        for directory in vr.cell_paths().values():
            for name in ("run.sh", "config.yaml"):
                self.assertIn((directory / name).relative_to(ROOT).as_posix(), paths)

    def test_filter_and_lookup(self):
        cli = [sys.executable, ROOT / "scripts/reproduce.py"]
        table = subprocess.check_output(
            cli + ["--list", "--dataset", "molbbbp", "--domain", "size", "--backbone", "gcn"],
            text=True,
        )
        result = list(csv.DictReader(io.StringIO(table)))
        self.assertEqual(
            {r["cell"] for r in result}, {"BS_GCN_" + m for m in ["ERM", "Mix", "FLAG", "AIA"]}
        )
        msg = subprocess.check_output(cli + ["--cell", "BS_GCN_ERM"], text=True)
        self.assertIn("BS_GCN_ERM", msg)

    def test_unknown_seed(self):
        cli = [
            sys.executable,
            ROOT / "scripts/reproduce.py",
            "--cell",
            "BS_GCN_ERM",
            "--seed",
            "-1",
        ]
        bad = subprocess.run(cli, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("Available seeds", bad.stderr)

    def test_source_contains_only_expected_records(self):
        check_local_paths()
        paths = release.source_paths()
        bundled = {p for p in paths if Path(p).suffix in {".jsonl", ".npz"}}
        self.assertEqual(bundled, record_members())
        self.assertEqual(sum(p.endswith(".jsonl") for p in bundled), 304)
        self.assertEqual(sum(p.endswith(".npz") for p in bundled), 304)
        self.assertFalse(any(Path(p).suffix in {".pt", ".zip"} for p in paths))

    def test_one_seed_from_repository(self):
        cli = [
            sys.executable,
            ROOT / "scripts/reproduce.py",
            "--cell",
            "BS_GCN_ERM",
            "--seed",
            "671101",
        ]
        self.assertIn("seed 671101", subprocess.check_output(cli, text=True))

    def test_launcher_uses_one_seed(self):
        exp = ROOT / "experiments/molbbbp-size/gcn/erm"
        seeds = vr.config(exp / "config.yaml")["seeds"]
        for args, seed in [([], seeds[0]), (["--seed", str(seeds[1])], seeds[1])]:
            with self.subTest(seed=seed):
                output = subprocess.check_output(["bash", exp / "run.sh", *args], text=True)
                log = exp / "logs" / f"seed_{seed}.jsonl"
                value = json.loads(log.read_text().splitlines()[-1])["test_percent"]
                self.assertEqual(len(output.splitlines()), 1)
                self.assertIn(f"BS_GCN_ERM seed {seed} | saved test ROC-AUC {value:.2f}%", output)

    def test_invalid_run_prediction(self):
        def wrong_predictions(_, name):
            if name.endswith(".npz"):
                buf = io.BytesIO()
                np.savez(buf, labels=[0], logits=[0], sample_ids=[-1])
                return buf.getvalue()
            return (ROOT / name).read_bytes()

        with patch("verify.LocalRecords.read", wrong_predictions):
            with self.assertRaisesRegex(ValueError, "indices"):
                check_records(cell="BS_GCN_ERM", seed=671101)


if __name__ == "__main__":
    unittest.main()
