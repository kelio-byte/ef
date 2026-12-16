"""Lossless SPE tokenization for raw products; never retokenize intermediate states."""
from pathlib import Path

from .utils.tokens import UNK_TOKEN


def _load_tokenizer(codes_path: Path, *, merges: int = -1):
    """作用：载入 SmilesPE 分词器。输入：SPE 规则文件和合并次数。输出：配置好的 tokenizer。"""
    try:
        from SmilesPE.tokenizer import SPE_Tokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "SmilesPE is required; install it with "
            "python -m pip install 'SmilesPE==0.0.3'"
        ) from exc
    codes = codes_path.open()
    try:
        tokenizer = SPE_Tokenizer(codes, merges=merges)
    finally:
        codes.close()
    return tokenizer


def tokenize_smiles(tokenizer, smiles: str) -> list[str]:
    """作用：确定性地切分一条 SMILES 并检查可逆性。输入：分词器和完整 SMILES。输出：SPE token 列表。"""
    tokens = tokenizer.tokenize(smiles, dropout=0).split()
    restored = "".join(tokens)
    if restored != smiles:
        raise ValueError(
            "SPE tokenization is not lossless: "
            f"original={smiles!r}, restored={restored!r}"
        )
    return tokens


class Tokenizer:
    def __init__(self, token2id, codes_path, merges=500):
        self.token2id = token2id
        self.id2token = {i: t for t, i in token2id.items()}
        self.codes_path = Path(codes_path)
        self.merges = merges
        self._spe = None

    def encode(self, product: str, *, tokenized=False) -> tuple[int, ...]:
        if tokenized:
            tokens = product.split()
        else:
            if self._spe is None:
                self._spe = _load_tokenizer(self.codes_path, merges=self.merges)
            tokens = tokenize_smiles(self._spe, product.strip())
        return tuple(self.token2id.get(token, UNK_TOKEN) for token in tokens)

    def decode(self, ids, separator=" "):
        return separator.join(self.id2token[i] for i in ids)
