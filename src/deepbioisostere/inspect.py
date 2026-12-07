"""Molecule inspection and property-delta formatting for CLI, MCP, and app callers."""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from typing import Any
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import FragmentMatcher

from .brics.brics import BRICSModule
from .dataset import InferenceDataset
from .property import calc_logP, calc_Mw, calc_QED, calc_SAscore

__all__ = [
    "MAX_HEAVY_ATOMS",
    "compute_properties",
    "enrich_with_deltas",
    "format_generation_records",
    "inspect_molecule",
    "resolve_molecule_input",
    "validate_leaving_fragment",
]

_CHEMBL_ID_RE = re.compile(r"^CHEMBL\d+$", re.IGNORECASE)
_NAME_RESOLVE_TIMEOUT_S = 8.0
_MAX_QUERY_LEN = 2000
_MAX_NAME_QUERY_LEN = 200
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_NAME_CACHE_SIZE = 256
MAX_HEAVY_ATOMS = 150
_ALLOWED_LOOKUP_HOSTS = frozenset({"www.ebi.ac.uk", "pubchem.ncbi.nlm.nih.gov"})
# Tokens that indicate a malformed SMILES rather than a drug/IUPAC name.
_SMILES_HINT_RE = re.compile(
    r"[=#@\\/*%]|\[[^\]]*[+\-@H*][^\]]*\]|[cnos][1-9]"
)
_NAME_CACHE: OrderedDict[str, tuple[str, str]] = OrderedDict()
_NAME_CACHE_LOCK = threading.Lock()


class _NoRedirectHandler(HTTPRedirectHandler):
    """Refuse HTTP redirects so public name lookups cannot downgrade or redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = build_opener(_NoRedirectHandler())


def _looks_like_smiles(query: str) -> bool:
    """Return True if a query looks like SMILES syntax or a labeled SMILES row."""
    tokens = query.split()
    if not tokens:
        return False
    if any(_SMILES_HINT_RE.search(tok) for tok in tokens):
        return True
    return len(tokens) > 1 and Chem.MolFromSmiles(tokens[0]) is not None


def _fetch_json(url: str) -> dict[str, Any] | None:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted, got {url!r}.")
    host = url.split("/", 3)[2].lower()
    if host not in _ALLOWED_LOOKUP_HOSTS:
        raise ValueError(f"Disallowed lookup host {host!r}.")
    from . import __version__

    req = Request(url, headers={"User-Agent": f"deepbioisostere/{__version__}"})
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=_NAME_RESOLVE_TIMEOUT_S) as resp:
            if resp.status != 200:
                return None
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                return None
            return json.loads(raw.decode("utf-8"))
    except (URLError, TimeoutError, ValueError, OSError):
        return None


def _lookup_external_name(query: str) -> tuple[str, str] | None:
    """Resolve a ChEMBL ID or drug/IUPAC name to (smiles, source_label) via public APIs."""
    if query in (".", ".."):
        return None
    with _NAME_CACHE_LOCK:
        if query in _NAME_CACHE:
            _NAME_CACHE.move_to_end(query)
            return _NAME_CACHE[query]

    result: tuple[str, str] | None = None
    if _CHEMBL_ID_RE.match(query):
        chembl_id = query.upper()
        data = _fetch_json(
            f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json"
        )
        if data:
            smi = (data.get("molecule_structures") or {}).get("canonical_smiles")
            if smi:
                result = (smi, f"ChEMBL ({chembl_id})")
    else:
        data = _fetch_json(
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{quote(query, safe='')}/property/"
            "IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON"
        )
        if data:
            props_list = (data.get("PropertyTable") or {}).get("Properties") or []
            if props_list:
                props = props_list[0]
                smi = (
                    props.get("SMILES")
                    or props.get("IsomericSMILES")
                    or props.get("CanonicalSMILES")
                    or props.get("ConnectivitySMILES")
                )
                if smi:
                    result = (smi, f"PubChem ({query})")

    # Cache only successful resolutions so transient network failures recover cleanly.
    if result is not None:
        with _NAME_CACHE_LOCK:
            while len(_NAME_CACHE) >= _NAME_CACHE_SIZE:
                _NAME_CACHE.popitem(last=False)
            _NAME_CACHE[query] = result
    return result


def resolve_molecule_input(
    query: str, *, allow_name_lookup: bool = False
) -> tuple[str, str | None]:
    """Resolve a SMILES string (or opt-in ChEMBL ID / drug name) into ``(smiles, source)``.

    Local-only by default: valid SMILES are parsed locally and invalid SMILES raise
    ``ValueError`` without touching any network. Public ChEMBL/PubChem lookup only runs
    when ``allow_name_lookup=True`` and ``DEEPBIOISOSTERE_OFFLINE`` is not enabled.
    """
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Empty molecule input.")
    if len(cleaned) > _MAX_QUERY_LEN or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("Invalid molecule input (too long or contains control characters).")

    # Fast local SMILES parse first (reject internal whitespace so RDKit never
    # silently truncates a SMILES at a stray space).
    if not any(ch.isspace() for ch in cleaned) and Chem.MolFromSmiles(cleaned) is not None:
        return cleaned, None

    offline = os.environ.get("DEEPBIOISOSTERE_OFFLINE", "").lower() in (
        "1",
        "true",
        "yes",
    )
    if (
        allow_name_lookup
        and not offline
        and len(cleaned) <= _MAX_NAME_QUERY_LEN
        and not _looks_like_smiles(cleaned)
    ):
        resolved = _lookup_external_name(cleaned)
        if resolved is not None:
            smi, source = resolved
            if not any(ch.isspace() for ch in smi) and Chem.MolFromSmiles(smi) is not None:
                return smi, source

    if not allow_name_lookup:
        raise ValueError(
            f"Invalid SMILES: {query!r}. "
            "If this is a drug name or ChEMBL ID, explicitly enable name resolution."
        )
    raise ValueError(f"Invalid SMILES or unresolved molecule name: {query!r}")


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


def inspect_molecule(
    smiles: str, *, allow_name_lookup: bool = False
) -> dict[str, Any]:
    """Validate a SMILES (or opt-in drug name / ChEMBL ID), compute properties, and list BRICS sites.

    The returned ``fragments`` match the exact allowed leaving subgraphs used by
    ``Generator.generate`` and ``Generator.generate_with_leaving_frag``: passing
    any pinnable item's ``fragment_smiles`` and ``anchor_atom_idx`` pins that exact site.
    """
    resolved_smiles, resolved_from = resolve_molecule_input(
        smiles, allow_name_lookup=allow_name_lookup
    )
    mol = Chem.MolFromSmiles(resolved_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        raise ValueError(
            f"Molecule has {mol.GetNumHeavyAtoms()} heavy atoms, exceeding the "
            f"{MAX_HEAVY_ATOMS}-heavy-atom limit."
        )
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError(
            "Input SMILES contains dummy/wildcard atoms ('*'), which are not supported "
            "for whole-molecule bioisosteric replacement."
        )

    canonical = Chem.MolToSmiles(mol)
    props = {k: round(v, 4) for k, v in compute_properties(mol).items()}

    if len(Chem.GetMolFrags(mol)) > 1:
        return {
            "query": smiles,
            "smiles": resolved_smiles,
            "canonical_smiles": canonical,
            "resolved_from": resolved_from,
            "num_heavy_atoms": mol.GetNumHeavyAtoms(),
            "properties": props,
            "can_modify": False,
            "reason": (
                "Multi-component or salt SMILES is not supported; strip counterions "
                "or salts and pass a single parent molecule."
            ),
            "fragments": [],
        }

    data = InferenceDataset.parse_smiles(resolved_smiles)
    if data is None or data.num_allowed_subgraph == 0:
        return {
            "query": smiles,
            "smiles": resolved_smiles,
            "canonical_smiles": canonical,
            "resolved_from": resolved_from,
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
                "pinnable": anchor_atom_idx is not None,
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
        "query": smiles,
        "smiles": resolved_smiles,
        "canonical_smiles": canonical,
        "resolved_from": resolved_from,
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "properties": props,
        "can_modify": True,
        "num_replaceable_fragments": len(fragments),
        "fragments": fragments,
    }


def validate_leaving_fragment(
    smiles: str, leaving_frag: str, atom_idx: int
) -> None:
    """Validate that ``(leaving_frag, atom_idx)`` pins an allowed BRICS subgraph.

    Raises ``ValueError`` upfront before loading any checkpoint or fragment library.
    """
    cleaned_frag = leaving_frag.strip() if leaving_frag else ""
    if not cleaned_frag or any(ch.isspace() for ch in cleaned_frag):
        raise ValueError(f"Invalid leaving_frag SMILES: {leaving_frag!r}.")
    if atom_idx < 0:
        raise ValueError(f"atom_idx must be >= 0, got {atom_idx}.")
    frag_mol = Chem.MolFromSmiles(cleaned_frag)
    if frag_mol is None:
        raise ValueError(f"Invalid leaving_frag SMILES: {leaving_frag!r}.")

    ds = InferenceDataset(smiles_list=[smiles], conditioner=None, prop_dict_list=None)
    ds.set_leaving_frag_inform([cleaned_frag], [int(atom_idx)])
    item = ds[0]
    if item is None or item["data"].num_allowed_subgraph != 1:
        raise ValueError(
            f"leaving_frag={leaving_frag!r} with atom_idx={atom_idx} does not match "
            "a valid replaceable BRICS fragment on this molecule. Call inspect_molecule "
            "first and copy a fragment_smiles and anchor_atom_idx with pinnable=true."
        )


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
