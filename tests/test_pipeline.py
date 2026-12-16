import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

from tools.molecule_analysis.smiles import canonicalize, components, is_valid, structure
from tools.edit_flows.inference import DATA, ROOT
from evaluation.metrics import aggregate_canonical_predictions
from evaluation.ranking import rank_views


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)


class PipelineTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("SmilesPE") and
                         (ROOT / "data/raw/USPTO_50K_PtoR_aug20_#global#").exists(), "Needs SPE assets")
    def test_spe(self):
        with tempfile.TemporaryDirectory() as tmp:
            run("scripts/preprocess.py", "spe", "--splits", "train", "--max-lines", "2",
                "--output-dir", tmp)
            for side in ("src", "tgt"):
                name = f"train/{side}-train.txt"
                with (DATA / name).open() as stream:
                    self.assertEqual((Path(tmp) / name).read_text(), next(stream) + next(stream))

    def test_chemistry(self):
        self.assertFalse(is_valid("C("))
        self.assertEqual(canonicalize("[CH3:1]C"), "CC")
        self.assertEqual(components("CC.O"), ("CC", "O"))
        self.assertEqual(structure("C1CC1")["rings"], 1)

    def test_rankings(self):
        views = [["CC", "CC", "CC", "O"], ["O", "Q", "Q", "Q"]]
        view, invalid = rank_views(views)
        raw, _ = rank_views(views, "raw_frequency")
        self.assertEqual(invalid, [0, 1, 1, 1])
        self.assertEqual((view[0].smiles, raw[0].smiles), ("O", "CC"))
        self.assertEqual((view[0].raw_frequency, view[0].view_support), (2, 2))
        result = aggregate_canonical_predictions(
            [("CC", "CC")] * 3 + [("O", "O")] * 2 + [("", "")] * 3,
            [("O", "O")], 2, 4)
        self.assertEqual(result["metrics_version"], 2)
        self.assertEqual(result["candidate_count"], 8)
        self.assertEqual(result["invalid_candidate_count"], 3)
        self.assertEqual(result["correct_candidate_count"], 2)
        self.assertEqual(result["correct_view_count"], 2)
        self.assertEqual(result["aggregation_metrics"]["raw_frequency"]["top_k_hits"][0], 0)
        self.assertEqual(result["aggregation_metrics"]["view_support"]["top_k_hits"][0], 1)
        self.assertEqual(rank_views([["O.CC"]])[0][0].max_frag, "CC")

    @unittest.skipUnless(DATA.exists(), "Requires local M500 data")
    def test_preprocess_and_train_one_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, data, output = base / "source", base / "data", base / "run"
            source.mkdir()
            shutil.copy(DATA / "example.vocab.src", source)
            for split in ("train", "val"):
                (source / split).mkdir()
                for side in ("src", "tgt"):
                    name = f"{split}/{side}-{split}.txt"
                    with (DATA / name).open() as stream:
                        (source / name).write_text(next(stream) + next(stream))
            run("scripts/preprocess.py", "--source", source, "--output", data, "--workers", "1")
            config = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
            cfg = config["retro"]
            cfg.update(total_steps=1, batch_size=2, val_batch_size=2, data_dir=str(data),
                       num_workers=0, keep_checkpoints=1, save_best_checkpoint=False)
            cfg["monitoring"]["interval"] = 1
            cfg["tensorboard"]["log_interval"] = 1
            path = base / "train.yaml"
            path.write_text(yaml.safe_dump(config))
            run("scripts/train.py", "--config", path, "--run_dir", output, "--device", "cpu")
            record = json.loads((output / "validation_history.jsonl").read_text())
            self.assertEqual(record["step"], 1)
            self.assertEqual(record["metrics"]["views"], 2)
            self.assertIn("val_loss", record)
            self.assertIn("cemr", record["metrics"])
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(output / "tensorboard")).Reload()
            for tag in ("validation/val_loss", "validation/cemr"):
                self.assertEqual(events.Scalars(tag)[0].step, 1)
