"""用途：将 global 编码的 SMILES 顺序还原为普通 SMILES。
输入：global SMILES 字符串。
输出：还原后的 SMILES 字符串。
"""

import re
from functools import lru_cache

from rdkit import Chem, rdBase

dot_bracket_regex = re.compile("(\\(|\\)|\\.|[^\\(\\)\\.]+)")


def inverse_global_align(smiles: str):
    """作用：还原 global 表示中的分支与组分顺序。输入：global SMILES 字符串。输出：普通 SMILES 字符串。"""
    smiles = "." + smiles + ")"
    stack = []
    level = []
    res = []
    for c in dot_bracket_regex.findall(smiles):
        if c == ".":
            stack.append("")
            level.append(0)
            continue
        if c == "(":
            level[-1] += 1
        if c == ")":
            while len(level) != 0 and level[-1] == 0:
                res.append(stack.pop())
                level.pop()
            if len(level) == 0:
                break
            level[-1] -= 1
        if c == ")":
            if stack[-1][-1] == "(":
                stack[-1] = stack[-1][:-1]
            else:
                stack[-1] += c
        else:
            stack[-1] += c
    res.reverse()
    return ".".join(res)


def parse_smiles(smiles: str):
    """Parse ordinary SMILES, not the model's global notation."""
    if not smiles.strip():
        return None
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles, sanitize=True)


def is_valid(smiles: str) -> bool:
    return parse_smiles(smiles) is not None


def components(smiles: str) -> tuple[str, ...]:
    mol = parse_smiles(smiles)
    if mol is None:
        return ()
    return tuple(Chem.MolToSmiles(part) for part in Chem.GetMolFrags(mol, asMols=True))


def structure(smiles: str) -> dict | None:
    mol = parse_smiles(smiles)
    if mol is None:
        return None
    return dict(atoms=mol.GetNumAtoms(), bonds=mol.GetNumBonds(),
                rings=mol.GetRingInfo().NumRings(), fragments=len(Chem.GetMolFrags(mol)))


def canonicalize(smiles: str) -> str:
    """Canonical isomeric SMILES without atom maps, or empty on failure."""
    mol = parse_smiles(smiles)
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except (RuntimeError, ValueError):
        return ""


@lru_cache(maxsize=8192)
def canonicalize_smiles_clear_map(smiles, return_max_frag=True):
    """Baseline global decoding; ties for MaxFrag keep canonical component order."""
    smi = canonicalize(inverse_global_align(smiles))
    if not return_max_frag:
        return smi
    fragments = [(part, mol.GetNumAtoms()) for part in smi.split(".")
                 if (mol := parse_smiles(part)) is not None]
    largest = max(fragments, key=lambda item: item[1])[0] if fragments else ""
    return smi, canonicalize_smiles_clear_map(largest, False) if largest else ""
