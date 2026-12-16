"""Molecular analysis on ordinary SMILES, independent of generation and labels."""

from .smiles import canonicalize, components, is_valid, parse_smiles, structure

parse = parse_smiles

__all__ = ["parse", "parse_smiles", "canonicalize", "components", "is_valid", "structure"]
