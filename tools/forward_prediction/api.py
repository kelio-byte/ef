"""Label-free forward inference for ordinary, unmapped reactant SMILES."""
from dataclasses import dataclass
from pathlib import Path
import re

import torch
from torch.nn.utils.rnn import pad_sequence
from rdkit import Chem

from tools.molecule_analysis.smiles import canonicalize, parse_smiles
from .model import MolecularTransformer, translate


MODELS = Path(__file__).resolve().parents[2] / "frozen_models" / "forward_prediction"
TOKEN = re.compile(r"\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9]")


@dataclass(frozen=True)
class Prediction:
    product: str
    raw: str
    log_score: float
    unknown_tokens: tuple[str, ...]
    finished: bool


class ForwardPredictionAPI:
    def __init__(self, checkpoint=None, *, device="cpu", separated=False, stereo=True):
        self.device = torch.device(device)
        self.separated = separated
        self.stereo = stereo
        if checkpoint is None:
            variant = "separated" if separated else "mixed"
            checkpoint = MODELS / f"STEREO_{variant}_augm_model_average_20.pt"
        paths = checkpoint if isinstance(checkpoint, (list, tuple)) else [checkpoint]
        if not paths:
            raise ValueError("Missing checkpoint")
        with torch.random.fork_rng(devices=[]):
            self.models = [MolecularTransformer(p).to(self.device) for p in paths]
        self.tokens = self.models[0].tokens
        if any(model.tokens != self.tokens for model in self.models):
            raise ValueError("Ensemble vocabularies differ")
        self.ids = {v: i for i, v in enumerate(self.tokens)}
        if separated and ">" not in self.ids:
            raise ValueError("Separated inputs require a checkpoint with a reagent separator")

    def _canonical(self, text):
        if not isinstance(text, str) or ">" in text or any(c.isspace() for c in text):
            raise ValueError("Expected ordinary dot-separated SMILES without spaces")
        mol = parse_smiles(text)
        if mol is None:
            raise ValueError("Invalid input SMILES")
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(mol, isomericSmiles=self.stereo)

    def _encode(self, reactants, reagents):
        text = self._canonical(reactants)
        extra = self._canonical(reagents) if reagents else ""
        if self.separated:
            text += ">" + extra
        elif extra:
            text = self._canonical(text + "." + extra)
        tokens = TOKEN.findall(text)
        if "".join(tokens) != text or len(tokens) > 5000:
            raise ValueError("Unsupported SMILES syntax or length")
        unknown = tuple(t for t in tokens if t not in self.ids)
        return torch.tensor([self.ids.get(t, 0) for t in tokens]), unknown

    def predict(self, reactants, *, reagents="", **kwargs):
        return self.predict_batch([reactants], reagents=[reagents], **kwargs)[0]

    def predict_batch(self, reactants, *, reagents=None, beam_size=5, max_length=200, batch_size=16):
        if isinstance(reactants, str) or isinstance(reagents, str):
            raise TypeError("Use predict for single strings")
        if any(type(v) is not int or v < 1 for v in (beam_size, max_length, batch_size)):
            raise ValueError("Expected positive integer decoding parameters")
        if max_length > 5000 or beam_size > len(self.tokens):
            raise ValueError("Decoding parameters exceed model limits")
        reactants = list(reactants)
        reagents = [""] * len(reactants) if reagents is None else list(reagents)
        if len(reactants) != len(reagents):
            raise ValueError("Reactant and reagent batches must have equal lengths")
        results = []
        for start in range(0, len(reactants), batch_size):
            batch = [self._encode(reactants[i], reagents[i])
                     for i in range(start, min(start + batch_size, len(reactants)))]
            src = pad_sequence([x for x, _ in batch], batch_first=True, padding_value=1)
            rows = translate(self.models, src.to(self.device), beam_size, max_length)
            for (ids, score, finished), (_, unknown) in zip(rows, batch):
                raw = "".join(self.tokens[i] for i in ids)
                product = canonicalize(raw) if finished else ""
                results.append(Prediction(product, raw, score, unknown, finished))
        return results
