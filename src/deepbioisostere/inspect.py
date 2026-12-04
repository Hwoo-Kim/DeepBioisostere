"""Molecule inspection and property-delta formatting for CLI, MCP, and app callers."""

from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import FragmentMatcher

from .brics.brics import BRICSModule
from .dataset import InferenceDataset
from .property import calc_logP, calc_Mw, calc_QED, calc_SAscore

__all__ = [
    "compute_properties",
    "enrich_with_deltas",
    "format_generation_records",
    "inspect_molecule",
]


def _strip_dummy_isotopes(frag_smi: str) -> tuple[str, int]:
    """Return a clean ``[*]`` fragment SMILES and the number of attachment points."""
    frag_mol = Chem.MolFromSmiles(frag_smi)
    if frag_mol is None:
        return frag_smi, frag_smi.count("*")
    attachments = 0
    for atom in frag_mol.GetAtoms():
        if atom.GetSymbol() == "*":
            atom.SetIsotope(0)
            attachments += 1
    return Chem.MolToSmiles(frag_mol), attachments


def _choose_anchor_atom(
    mol: Chem.Mol, clean_frag_smi: str, atoms_in_subgraph: list[int]
) -> int | None:
    """Pick an atom index in ``atoms_in_subgraph`` that ``set_leaving_frag`` resolves uniquely.

    ``InferenceDataset.set_leaving_frag`` accepts the first RDKit FragmentMatcher hit
    containing ``atom_idx`` as a non-dummy atom. For symmetric or branched linkers
    (e.g. ``*N(*)C`` attached to another carbon), picking the branching hub can hit
    an unintended match first; choosing a leaf atom in the subgraph avoids that.
    """
    frag_mol = Chem.MolFromSmiles(clean_frag_smi)
    if frag_mol is None:
        return None
    dummy_idxs = {
        atom.GetIdx() for atom in frag_mol.GetAtoms() if atom.GetSymbol() == "*"
    }
    matcher = FragmentMatcher.FragmentMatcher()
    matcher.Init(clean_frag_smi)
    matches = matcher.GetMatches(mol)

    target = sorted(atoms_in_subgraph)
    for candidate_idx in target:
        for match_with_dummy in matches:
            if (
                candidate_idx in match_with_dummy
                and match_with_dummy.index(candidate_idx) not in dummy_idxs
            ):
                matched_atoms = sorted(
                    atom_i
                    for pos, atom_i in enumerate(match_with_dummy)
                    if pos not in dummy_idxs
                )
                if matched_atoms == target:
                    return candidate_idx
                break
    return None


def compute_properties(mol: Chem.Mol) -> dict[str, float]:
    """Compute the four standard physicochemical properties for an RDKit Mol."""
    return {
        "logp": float(calc_logP(mol)),
        "mw": float(calc_Mw(mol)),
        "qed": float(calc_QED(mol)),
        "sa": float(calc_SAscore(mol)),
    }


def inspect_molecule(smiles: str) -> dict[str, Any]:
    """Validate a SMILES string, compute baseline properties, and list BRICS sites.

    The returned ``fragments`` match the exact allowed leaving subgraphs used by
    ``Generator.generate`` and ``Generator.generate_with_leaving_frag``: passing
    any item's ``fragment_smiles`` and ``anchor_atom_idx`` pins that exact site.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    canonical = Chem.MolToSmiles(mol)
    props = {k: round(v, 4) for k, v in compute_properties(mol).items()}

    data = InferenceDataset.parse_smiles(smiles)
    if data is None or data.num_allowed_subgraph == 0:
        return {
            "smiles": smiles,
            "canonical_smiles": canonical,
            "num_heavy_atoms": mol.GetNumHeavyAtoms(),
            "properties": props,
            "can_modify": False,
            "reason": (
                "No replaceable BRICS fragment found (molecule has no BRICS bond "
                "or no fragment within the 12-heavy-atom and half-molecule limits)."
            ),
            "fragments": [],
        }

    atom_frag_indice = [int(x) for x in data.atom_frag_indice.split(",")]
    frag_atom_indice: dict[int, list[int]] = {}
    for atom_idx, frag_id in enumerate(atom_frag_indice):
        frag_atom_indice.setdefault(frag_id, []).append(atom_idx)

    fragments: list[dict[str, Any]] = []
    for subgraph_idx in range(data.num_allowed_subgraph):
        pos = torch.argwhere(data.allowed_subgraph_idx == subgraph_idx).squeeze(dim=-1)
        frag_ids = data.allowed_subgraph[pos].tolist()
        if isinstance(frag_ids, int):
            frag_ids = [frag_ids]

        atoms_in_subgraph: list[int] = []
        for frag_id in frag_ids:
            atoms_in_subgraph.extend(frag_atom_indice[frag_id])
        atoms_in_subgraph.sort()

        _, brics_smi, _ = BRICSModule.get_adjacent_fragments(mol, atoms_in_subgraph)
        clean_smi, num_attachments = _strip_dummy_isotopes(brics_smi)
        anchor_atom_idx = _choose_anchor_atom(mol, clean_smi, atoms_in_subgraph)

        fragments.append(
            {
                "fragment_smiles": clean_smi,
                "brics_smiles": brics_smi,
                "anchor_atom_idx": anchor_atom_idx,
                "atom_indices": atoms_in_subgraph,
                "num_heavy_atoms": len(atoms_in_subgraph),
                "num_attachments": num_attachments,
                "brics_types": list(data.brics_types[subgraph_idx]),
            }
        )

    fragments.sort(
        key=lambda item: (
            item["num_heavy_atoms"],
            item["atom_indices"][0],
        )
    )

    return {
        "smiles": smiles,
        "canonical_smiles": canonical,
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "properties": props,
        "can_modify": True,
        "num_replaceable_fragments": len(fragments),
        "fragments": fragments,
    }


def enrich_with_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a generation DataFrame with input properties and deltas."""
    enriched = df.copy()
    baseline_cols = ["INPUT-LOGP", "INPUT-MW", "INPUT-QED", "INPUT-SA"]
    delta_cols = ["DELTA-LOGP", "DELTA-MW", "DELTA-QED", "DELTA-SA"]
    if enriched.empty:
        for col in baseline_cols + delta_cols:
            enriched[col] = pd.Series(dtype=float)
        return enriched

    cache: dict[str, dict[str, float]] = {}
    for smi in enriched["INPUT-MOL-SMI"].unique():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            cache[smi] = {"logp": float("nan"), "mw": float("nan"), "qed": float("nan"), "sa": float("nan")}
        else:
            cache[smi] = compute_properties(mol)

    for prop_key, col_name in [
        ("logp", "LOGP"),
        ("mw", "MW"),
        ("qed", "QED"),
        ("sa", "SA"),
    ]:
        base = enriched["INPUT-MOL-SMI"].map(lambda s, k=prop_key: cache[s][k])
        enriched[f"INPUT-{col_name}"] = base
        enriched[f"DELTA-{col_name}"] = enriched[col_name] - base

    return enriched


def format_generation_records(
    df: pd.DataFrame, *, top_k: int | None = None
) -> list[dict[str, Any]]:
    """Convert a generation DataFrame into compact JSON-friendly candidate records."""
    enriched = enrich_with_deltas(df)
    if top_k is not None:
        enriched = enriched.head(top_k)

    records: list[dict[str, Any]] = []
    for row in enriched.to_dict(orient="records"):
        records.append(
            {
                "input_smiles": row["INPUT-MOL-SMI"],
                "smiles": row["GEN-MOL-SMI"],
                "leaving_fragment": row["LEAVING-FRAG-SMI"],
                "inserting_fragment": row["INSERTING-FRAG-SMI"],
                "probability": round(float(row["PREDICTED-PROB"]), 6),
                "properties": {
                    "logp": round(float(row["LOGP"]), 4),
                    "mw": round(float(row["MW"]), 4),
                    "qed": round(float(row["QED"]), 4),
                    "sa": round(float(row["SA"]), 4),
                },
                "deltas": {
                    "logp": round(float(row["DELTA-LOGP"]), 4),
                    "mw": round(float(row["DELTA-MW"]), 4),
                    "qed": round(float(row["DELTA-QED"]), 4),
                    "sa": round(float(row["DELTA-SA"]), 4),
                },
            }
        )
    return records
