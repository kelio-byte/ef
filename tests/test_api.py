from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools.edit_flows.api import EditFlowAPI
from tools.edit_flows.inference import CHECKPOINT, DATA, ROOT
from tools.edit_flows.state import EditState, EditAction, EditTrajectory, SamplingConfig
from evaluation.ranking import rank_candidates
from tools.molecule_analysis.smiles import canonicalize_smiles_clear_map
from test_pipeline import run


@unittest.skipUnless(CHECKPOINT.exists() and DATA.exists(), "Requires local baseline assets")
class APITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = EditFlowAPI()
        with (DATA / "dev1000/src.txt").open() as products:
            cls.view = next(products).strip()
        cls.initial = cls.api.initial_state(cls.view, tokenized=True)

    @unittest.skipUnless(importlib.util.find_spec("SmilesPE"), "Needs preprocess extra")
    def test_raw(self):
        self.assertEqual(self.initial, self.api.initial_state(self.view.replace(" ", "")))
        self.assertEqual(len(self.api.generate("CCO", n_runs=1).raw[0]), 1)

    def test_rates_and_independent_edits(self):
        state = self.api.initial_state("C O", tokenized=True)
        dot = self.api.tokenizer.token2id["."]
        original = state.to_json()
        rng = torch.get_rng_state()
        with patch.object(self.api.model, "encode_product", wraps=self.api.model.encode_product) as encode:
            pred = self.api.predict_rates(state)
            a = self.api.apply_edit(state, EditAction("insert", 0, dot))
            b = self.api.apply_edit(state, EditAction("delete", 1))
            self.assertEqual(self.api.apply_edit(a, EditAction("delete", 1)), state)
            self.assertEqual(a.product, b.product)
            self.assertNotEqual(a.tokens, b.tokens)
            self.api.predict_rates(a, t=0.3)
            self.assertEqual(self.api.advance(a, 1).final_state.step, 1)
            self.api.advance(b, 1)
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(encode.call_args.args[0].tolist(), [list(state.product)])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(original, state.to_json())
        self.assertEqual(pred.insert.shape, (3,))
        self.assertTrue(pred.insert_mask.all())
        self.assertEqual(pred.delete_mask.tolist(), [False, True, True])
        self.assertEqual(pred.delete[0], 0)
        self.assertTrue(torch.allclose(pred.insert_token_probs.sum(1), torch.ones(3)))
        self.assertEqual(pred.insert_token_probs[:, :4].sum(), 0)
        self.assertTrue(torch.equal(pred.event_probabilities(.01)[0], 1 - torch.exp(-.01 * pred.insert)))

    def test_constraints(self):
        for action in [EditAction("insert", 0, i) for i in (0, 1, 2, 3, -1, 100000)] + [
            EditAction("delete", 0), EditAction("delete", -1), EditAction("delete", 999),
            EditAction("replace", 1, 4), EditAction("insert", 1), EditAction("delete", 1, 4)
        ]:
            with self.assertRaises(ValueError):
                self.api.apply_edit(self.initial, action)
        full = replace(self.initial, tokens=(1,) + (4,) * 95, width=96)
        with self.assertRaises(ValueError):
            self.api.apply_edit(full, EditAction("insert", 1, 4))

    def test_segmented_replay(self):
        full = self.api.generate(self.view, tokenized=True, n_runs=1, return_trajectories=True)
        path = full.trajectories[0][0]
        self.assertEqual(path.initial_state, self.initial)
        self.assertEqual(len(path.transitions), 100)
        self.assertEqual(self.api.tokenizer.decode(path.final_state.tokens[1:]), full.raw[0][0])
        self.assertTrue(any(not step.actions for step in path.transitions))
        self.assertTrue(any(step.actions for step in path.transitions))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.json"
            path.save(p)
            restored = EditTrajectory.load(p)
            self.assertEqual(restored, path)
        first = self.api.advance(self.initial, 30)
        self.assertEqual(first.final_state, restored.at(30))
        s = EditState.from_json(first.final_state.to_json())
        self.api.predict_rates(s)
        second = self.api.advance(s, 10)
        self.assertEqual(second.at(40), path.at(40))
        last = self.api.advance(second.final_state, 60)
        self.assertEqual(first.transitions + second.transitions + last.transitions, path.transitions)
        self.assertFalse(self.api.advance(last.final_state, 1).transitions)

    def test_fixed_grid_backends(self):
        for backend in ("cpu", "auto"):
            cfg = SamplingConfig(child_selection_backend=backend,
                                 n_steps=30, n_children=3)
            s = replace(self.initial, sampling=cfg)
            whole = self.api.advance(s, 30)
            first = self.api.advance(s, 3)
            last = self.api.advance(first.final_state, 27)
            self.assertEqual(whole.transitions, first.transitions + last.transitions)
            self.assertEqual(last.final_state.t, 1)
            self.assertEqual(len(whole.transitions), cfg.n_steps)
            for transition in whole.transitions:
                self.assertAlmostEqual(transition.h, 1 / cfg.n_steps, places=6)

    def test_simultaneous_events(self):
        state = self.api.initial_state("C O", tokenized=True, sampling=SamplingConfig(1))
        def actions(seeds, x, *args, **kwargs):
            ins = torch.zeros_like(x, dtype=torch.bool)
            ins[:, :2] = True
            delete = torch.zeros_like(ins)
            delete[:, 1] = True
            return dict(ins_mask=ins, del_mask=delete, ins_tokens=ins.long() * 4)
        with patch("tools.edit_flows.sampler._sample_actions_per_branch", actions):
            transition = self.api.advance(state, 1).transitions[0]
        self.assertEqual(transition.actions, (
            EditAction("insert", 0, 4), EditAction("delete", 1), EditAction("insert", 1, 4)))
        self.assertEqual(transition.after.tokens, (1, 4, 4, state.tokens[-1]))

    @unittest.skipUnless(os.getenv("EFRETRO_REGRESSION") == "1", "Opt in to 360-slot regression")
    def test_baseline(self):
        before = ROOT / "tests/fixtures/baseline"
        with tempfile.TemporaryDirectory() as tmp:
            run("scripts/inference.py", "--max-products", "40", "--output", tmp)
            run("scripts/evaluate.py", "--score-only", "--output", tmp, "--workers", "2")
            from evaluation.metrics import score
            with self.assertRaises(FileExistsError):
                score(Path(tmp) / "predictions.txt", DATA / "dev1000/tgt.txt")
            for name in ("predictions.txt", "metrics.json"):
                self.assertEqual((Path(tmp) / name).read_bytes(), (before / name).read_bytes())
            raw = [canonicalize_smiles_clear_map(line.replace(" ", "")) for line in
                   (Path(tmp) / "predictions.txt").read_text().splitlines()]
            expected = json.loads((before / "rankings.json").read_text())
            for mode in ("view_support", "raw_frequency"):
                ranks = [rank_candidates([raw[i:i+9] for i in range(j, j+180, 9)], mode)
                         for j in (0, 180)]
                self.assertEqual(json.loads(json.dumps(ranks)), expected[mode])
