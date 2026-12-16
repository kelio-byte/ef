"""Inference-only adapter for the official averaged OpenNMT checkpoints."""
from argparse import Namespace
from collections import Counter
import math

import torch
from torch import nn

from .layers import LayerNorm, TransformerDecoderLayer, TransformerEncoderLayer


class _Vocabulary:
    """Data-only holder for the serialized torchtext 0.3 Vocab attributes."""


class MolecularTransformer(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        with torch.serialization.safe_globals([
            (_Vocabulary, "torchtext.vocab.Vocab"), Namespace, Counter,
        ]):
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        vocab = dict(data["vocab"])
        self.tokens = vocab["src"].itos
        if self.tokens != vocab["tgt"].itos or self.tokens[:4] != ["<unk>", "<blank>", "<s>", "</s>"]:
            raise ValueError("Expected the shared Molecular Transformer vocabulary")
        opt = data["opt"]
        dim = opt.rnn_size
        args = dim, opt.heads, opt.transformer_ff, 0.0
        self.encoder = nn.Module()
        self.encoder.transformer = nn.ModuleList(
            TransformerEncoderLayer(*args) for _ in range(opt.enc_layers))
        self.decoder = nn.Module()
        self.decoder.transformer_layers = nn.ModuleList(
            TransformerDecoderLayer(*args) for _ in range(opt.dec_layers))
        for side in (self.encoder, self.decoder):
            side.layer_norm = LayerNorm(dim)
            side.embedding = nn.Embedding(len(self.tokens), dim)
            side.register_buffer("position", torch.empty(5000, 1, dim))
        self.generator = nn.Sequential(nn.Linear(dim, len(self.tokens)), nn.LogSoftmax(dim=-1))

        state = data["model"]
        for side in ("encoder", "decoder"):
            prefix = side + ".embeddings.make_embedding."
            state[side + ".embedding.weight"] = state.pop(prefix + "emb_luts.0.weight")
            state[side + ".position"] = state.pop(prefix + "pe.pe")
        # Incremental attention needs no 5000 x 5000 causal masks.
        for i in range(opt.dec_layers):
            state.pop(f"decoder.transformer_layers.{i}.mask")
        state.update({"generator." + k: v for k, v in data["generator"].items()})
        self.load_state_dict(state, strict=True)
        self.scale = math.sqrt(dim)
        self.eval()

    def encode(self, src, mask):
        x = self.encoder.embedding(src) * self.scale
        x = x + self.encoder.position[:src.size(1), 0]
        for layer in self.encoder.transformer:
            x = layer(x, mask)
        return self.encoder.layer_norm(x)

    def decode(self, token, step, memory, mask, cache):
        x = self.decoder.embedding(token[:, None]) * self.scale
        x = x + self.decoder.position[step]
        for layer, layer_cache in zip(self.decoder.transformer_layers, cache):
            x, attention = layer(x, memory, mask, layer_cache)
        return self.generator(self.decoder.layer_norm(x[:, 0])), attention[:, 0]


@torch.inference_mode()
def translate(models, src, beam_size, max_length):
    """Batched top-1 beam decoding. Scores are sums of token log probabilities."""
    pad, bos, eos = 1, 2, 3
    device = src.device
    size = src.size(0)
    mask = src.eq(pad).unsqueeze(1)
    memory = [model.encode(src, mask) for model in models]
    caches = [[dict(self_keys=None, self_values=None, memory_keys=None, memory_values=None)
               for _ in model.decoder.transformer_layers] for model in models]
    active = torch.arange(size, device=device)
    seq = torch.full((size, 1), bos, dtype=torch.long, device=device)
    scores = torch.zeros(size, 1, device=device)
    result = [None] * size
    vocab = len(models[0].tokens)
    for step in range(max_length):
        decoded = [model.decode(seq[:, -1], step, mem, mask, cache)
                   for model, mem, cache in zip(models, memory, caches)]
        logits = torch.stack([x[0] for x in decoded]).mean(0)
        candidates = logits.view(len(active), -1, vocab) + scores.unsqueeze(-1)
        scores, ids = candidates.flatten(1).topk(beam_size)
        previous_width = candidates.size(1)
        parent = ids // vocab + torch.arange(len(active), device=device)[:, None] * previous_width
        token = ids % vocab
        ended = token.eq(eos)
        done = ended[:, 0] | (step == max_length - 1)
        # A shorter completed hypothesis can outrank the later top beam.
        for row, col in ended.nonzero().tolist():
            index = active[row].item()
            score = scores[row, col].item()
            if result[index] is None or score > result[index][1]:
                result[index] = (seq[parent[row, col], 1:].tolist(), score, True)
        if step == max_length - 1:
            for row, index in enumerate(active.tolist()):
                if result[index] is None:
                    ids_out = seq[parent[row, 0], 1:].tolist() + [token[row, 0].item()]
                    result[index] = (ids_out, scores[row, 0].item(), False)
        if done.all():
            break
        scores = scores[~done]
        active = active[~done]
        parent = parent[~done].flatten()
        token = token[~done].flatten()
        seq = torch.cat([seq.index_select(0, parent), token[:, None]], dim=1)
        mask = mask.index_select(0, parent)
        memory = [m.index_select(0, parent) for m in memory]
        for cache in caches:
            for layer in cache:
                for key, value in layer.items():
                    layer[key] = value.index_select(0, parent)
        scores.masked_fill_(ended[~done], -torch.inf)
    return result
