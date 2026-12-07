"""MCP server exposing DeepBioisostere to AI agents.

Keeps loaded checkpoints and the 140,096-fragment library warm in memory across
tool calls so iterative medicinal chemistry loops run in seconds rather than
reloading ~7 GB of fragment features on every invocation.

Install optional dependencies with::

    pip install "deepbioisostere[mcp]"

Run locally over stdio (Claude Desktop, Cursor, Codex, Antigravity)::

    deepbioisostere-mcp
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer

if TYPE_CHECKING:
    from .generate import Generator

from .assets import (
    AVAILABLE_PROPERTY_SETS,
    VALID_PROPERTIES,
    default_cache_dir,
    hf_repo_id,
)

__all__ = ["create_server", "main", "mcp", "run_server"]

_logger = logging.getLogger("deepbioisostere.mcp")
_CACHE_LOCK = threading.Lock()
_GENERATOR_CACHE: OrderedDict[tuple[tuple[str, ...], str, str, bool], Generator] = (
    OrderedDict()
)

MAX_NUM_SAMPLES = 500
MAX_TOP_K = 200
MAX_BATCH_SIZE = 100
VALID_FRAG_TYPES = ("all", "train", "val", "test")
_DEVICE_RE = re.compile(r"^(?:cpu|mps|cuda(?::\d+)?)$")

PROPERTY_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "logp": {
        "name": "Lipophilicity (Crippen logP)",
        "direction": "negative lowers lipophilicity, positive raises it",
        "typical_delta": [-1.5, 1.5],
    },
    "mw": {
        "name": "Exact Molecular Weight (Da)",
        "direction": "0 holds molecular size steady; positive/negative shifts weight",
        "typical_delta": [-50.0, 50.0],
    },
    "qed": {
        "name": "Quantitative Estimate of Drug-likeness (0 to 1)",
        "direction": "positive improves drug-likeness; 0 preserves current QED",
        "typical_delta": [0.0, 0.2],
    },
    "sa": {
        "name": "Synthetic Accessibility Score (1 easy to 10 hard)",
        "direction": "negative makes the molecule easier to synthesize",
        "typical_delta": [-1.5, 0.0],
    },
}


def _configure_stderr_logging() -> None:
    """Route all package logs to stderr so MCP stdio JSON-RPC frames stay clean."""
    pkg_logger = logging.getLogger("deepbioisostere")
    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[deepbioisostere] %(message)s"))
        pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.propagate = False


def _validate_targets(targets: dict[str, float]) -> dict[str, float]:
    """Normalize and validate requested property targets against published checkpoints."""
    if not targets:
        raise ValueError(
            "targets must not be empty. Supported combinations: "
            + ", ".join("+".join(combo) for combo in AVAILABLE_PROPERTY_SETS)
        )
    normalized: dict[str, float] = {}
    for k, v in targets.items():
        val = float(v)
        if not math.isfinite(val):
            raise ValueError(f"Target value for {k!r} must be a finite number.")
        normalized[k.strip().lower()] = val
    unknown = [k for k in normalized if k not in VALID_PROPERTIES]
    if unknown:
        raise ValueError(
            f"Unknown property name(s): {', '.join(unknown)}. "
            f"Valid properties: {', '.join(VALID_PROPERTIES)}."
        )
    combo = tuple(sorted(normalized))
    if combo not in AVAILABLE_PROPERTY_SETS:
        available = ", ".join("+".join(c) for c in AVAILABLE_PROPERTY_SETS)
        raise ValueError(
            f"No published checkpoint for {'+'.join(combo)}. "
            f"Supported combinations: {available}."
        )
    return normalized


def _validate_device(device: str) -> str:
    """Validate and normalize a Torch device string before loading or caching."""
    cleaned = device.strip().lower()
    if not _DEVICE_RE.match(cleaned):
        raise ValueError(
            f"Unsupported device {device!r}. Use 'cpu', 'mps', 'cuda', or 'cuda:<index>'."
        )
    if cleaned == "cuda":
        cleaned = "cuda:0"
    if cleaned.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise ValueError(f"Requested device {cleaned!r}, but CUDA is not available.")
        idx = int(cleaned.split(":", 1)[1])
        if idx >= torch.cuda.device_count():
            raise ValueError(
                f"Requested device {cleaned!r}, but only {torch.cuda.device_count()} CUDA device(s) exist."
            )
    elif cleaned == "mps":
        import torch

        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("Requested device 'mps', but MPS is not available.")
    return cleaned


def _validate_frag_type(new_frag_type: str) -> str:
    cleaned = new_frag_type.strip().lower()
    if cleaned not in VALID_FRAG_TYPES:
        raise ValueError(
            f"Unsupported new_frag_type {new_frag_type!r}. "
            f"Choose one of: {', '.join(VALID_FRAG_TYPES)}."
        )
    return cleaned


def _max_cached_generators() -> int:
    raw = os.environ.get("DEEPBIOISOSTERE_MAX_CACHED_MODELS", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def _env_output_dir() -> Path | None:
    raw = os.environ.get("DEEPBIOISOSTERE_MCP_OUTPUT_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def _resolve_output_csv(
    output_csv: str | None,
    *,
    allow_file_output: bool,
    output_dir: Path | None,
) -> Path | None:
    """Validate and resolve an optional CSV write target with HTTP sandbox guards."""
    if output_csv is None:
        return None
    cleaned = output_csv.strip()
    if not cleaned:
        return None
    if not allow_file_output and output_dir is None:
        raise ValueError(
            "Server-side output_csv writes are disabled in HTTP mode. "
            "Omit output_csv to receive JSON summaries, or configure "
            "DEEPBIOISOSTERE_MCP_OUTPUT_DIR on the server."
        )
    if output_dir is not None:
        allowed_root = output_dir.expanduser().resolve()
        candidate = Path(cleaned).expanduser()
        if not candidate.is_absolute():
            candidate = allowed_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(allowed_root) or resolved == allowed_root:
            raise ValueError(
                f"output_csv must stay inside the configured output directory ({allowed_root.name})."
            )
        if resolved.suffix.lower() != ".csv":
            raise ValueError("output_csv must end with '.csv'.")
        return resolved
    return Path(cleaned).expanduser()


def _get_warm_generator(
    properties: tuple[str, ...],
    *,
    device: str = "cpu",
    new_frag_type: str = "all",
    ablation: bool = False,
) -> Generator:
    """Return a cached Generator for the requested checkpoint, loading on first use."""
    key = (properties, device, new_frag_type, ablation)
    if key in _GENERATOR_CACHE:
        _GENERATOR_CACHE.move_to_end(key)
        return _GENERATOR_CACHE[key]

    from .conditioning import Conditioner
    from .generate import Generator
    from .model import DeepBioisostere

    _logger.info(
        "Loading checkpoint (%s) and fragment library on %s (cached for future calls)...",
        ",".join(properties),
        device,
    )
    with contextlib.redirect_stdout(sys.stderr):
        model = DeepBioisostere.from_pretrained(
            properties=list(properties), ablation=ablation
        )
        conditioner = Conditioner(phase="generation", properties=list(properties))
        generator = Generator(
            model=model,
            conditioner=conditioner,
            properties=list(properties),
            device=device,
            # Keep num_cores=0 inside the long-lived server to avoid fork() RSS
            # duplication and macOS/asyncio fork hazards.
            num_cores=0,
            new_frag_type=new_frag_type,
            logger=_logger.info,
        )
    max_cached = _max_cached_generators()
    while len(_GENERATOR_CACHE) >= max_cached:
        _GENERATOR_CACHE.popitem(last=False)
        gc.collect()
    _GENERATOR_CACHE[key] = generator
    return generator


def list_supported_objectives_impl(*, expose_local_paths: bool = True) -> dict[str, Any]:
    """Return supported property combinations, delta guidance, and cache status."""
    from . import __version__

    payload: dict[str, Any] = {
        "package_version": __version__,
        "properties": PROPERTY_DESCRIPTIONS,
        "supported_combinations": [list(combo) for combo in AVAILABLE_PROPERTY_SETS],
        "warm_generators_loaded": [
            {"properties": list(k[0]), "device": k[1], "new_frag_type": k[2]}
            for k in _GENERATOR_CACHE
        ],
        "huggingface_repo": hf_repo_id(),
    }
    if expose_local_paths:
        payload["cache_directory"] = str(default_cache_dir())
    return payload


def inspect_molecule_impl(smiles: str) -> dict[str, Any]:
    """Inspect a molecule's baseline properties and replaceable BRICS fragments."""
    from .inspect import inspect_molecule

    with contextlib.redirect_stdout(sys.stderr):
        return inspect_molecule(smiles)


def suggest_bioisosteres_impl(
    smiles: str,
    targets: dict[str, float],
    num_samples: int = 20,
    top_k: int = 10,
    leaving_frag: str | None = None,
    atom_idx: int | None = None,
    device: str = "cpu",
    new_frag_type: str = "all",
    seed: int | None = None,
) -> dict[str, Any]:
    """Run autonomous or pinned-fragment bioisosteric replacement for one molecule."""
    if num_samples < 1 or num_samples > MAX_NUM_SAMPLES:
        raise ValueError(f"num_samples must be between 1 and {MAX_NUM_SAMPLES}.")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    if (leaving_frag is None) != (atom_idx is None):
        raise ValueError("leaving_frag and atom_idx must both be provided or both None.")

    normalized_targets = _validate_targets(targets)
    device = _validate_device(device)
    new_frag_type = _validate_frag_type(new_frag_type)
    properties = tuple(sorted(normalized_targets))

    from .inspect import format_generation_records, inspect_molecule
    from .utils import set_seed

    with contextlib.redirect_stdout(sys.stderr):
        mol_info = inspect_molecule(smiles)
    if not mol_info["can_modify"]:
        raise ValueError(f"Cannot modify {smiles!r}: {mol_info['reason']}")

    resolved_smi = mol_info["smiles"]

    t0 = time.perf_counter()
    with _CACHE_LOCK:
        cache_hit = (properties, device, new_frag_type, False) in _GENERATOR_CACHE
        generator = _get_warm_generator(
            properties, device=device, new_frag_type=new_frag_type
        )
        generator.num_sample_each_mol = num_samples
        with contextlib.redirect_stdout(sys.stderr):
            if seed is not None:
                set_seed(seed)
            if leaving_frag is not None and atom_idx is not None:
                df = generator.generate_with_leaving_frag(
                    [(resolved_smi, leaving_frag, atom_idx, dict(normalized_targets))]
                )
            else:
                df = generator.generate([(resolved_smi, dict(normalized_targets))])
    elapsed_s = round(time.perf_counter() - t0, 2)

    candidates = format_generation_records(df, top_k=top_k)
    payload: dict[str, Any] = {
        "input": {
            "query": mol_info["query"],
            "smiles": mol_info["smiles"],
            "canonical_smiles": mol_info["canonical_smiles"],
            "resolved_from": mol_info["resolved_from"],
            "properties": mol_info["properties"],
        },
        "targets": normalized_targets,
        "mode": "pinned_leaving_fragment" if leaving_frag else "autonomous",
        "cache_hit": cache_hit,
        "elapsed_seconds": elapsed_s,
        "num_generated": len(df),
        "candidates": candidates,
    }
    if leaving_frag is not None:
        payload["leaving_fragment"] = leaving_frag
        payload["atom_idx"] = atom_idx
    return payload


def batch_optimize_impl(
    smiles_list: list[str],
    targets: dict[str, float],
    output_csv: str | None = None,
    num_samples: int = 50,
    top_k_per_mol: int = 5,
    device: str = "cpu",
    new_frag_type: str = "all",
    seed: int | None = None,
    *,
    allow_file_output: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Optimize a batch of molecules, optionally write CSV to disk, and return a compact summary."""
    if not smiles_list:
        raise ValueError("smiles_list must not be empty.")
    if len(smiles_list) > MAX_BATCH_SIZE:
        raise ValueError(f"smiles_list must contain at most {MAX_BATCH_SIZE} molecules.")
    if num_samples < 1 or num_samples > MAX_NUM_SAMPLES:
        raise ValueError(f"num_samples must be between 1 and {MAX_NUM_SAMPLES}.")
    if top_k_per_mol < 1 or top_k_per_mol > MAX_TOP_K:
        raise ValueError(f"top_k_per_mol must be between 1 and {MAX_TOP_K}.")

    normalized_targets = _validate_targets(targets)
    device = _validate_device(device)
    new_frag_type = _validate_frag_type(new_frag_type)
    out_path = _resolve_output_csv(
        output_csv, allow_file_output=allow_file_output, output_dir=output_dir
    )
    properties = tuple(sorted(normalized_targets))

    from .inspect import enrich_with_deltas, format_generation_records, inspect_molecule
    from .utils import set_seed

    valid_inputs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    with contextlib.redirect_stdout(sys.stderr):
        for smi in smiles_list:
            try:
                info = inspect_molecule(smi)
            except ValueError as exc:
                skipped.append({"smiles": smi, "reason": str(exc)})
                continue
            if not info["can_modify"]:
                skipped.append({"smiles": smi, "reason": info["reason"]})
                continue
            valid_inputs.append(info)

    if not valid_inputs:
        raise ValueError("No valid modifiable molecules in smiles_list.")

    t0 = time.perf_counter()
    with _CACHE_LOCK:
        cache_hit = (properties, device, new_frag_type, False) in _GENERATOR_CACHE
        generator = _get_warm_generator(
            properties, device=device, new_frag_type=new_frag_type
        )
        generator.num_sample_each_mol = num_samples
        with contextlib.redirect_stdout(sys.stderr):
            if seed is not None:
                set_seed(seed)
            df = generator.generate(
                [(item["smiles"], dict(normalized_targets)) for item in valid_inputs]
            )
    elapsed_s = round(time.perf_counter() - t0, 2)

    if out_path is not None:
        enriched = enrich_with_deltas(df)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        enriched.to_csv(out_path, index=False)

    per_molecule: list[dict[str, Any]] = []
    for item in valid_inputs:
        sub = df[df["INPUT-MOL-SMI"] == item["smiles"]]
        per_molecule.append(
            {
                "input_smiles": item["smiles"],
                "baseline_properties": item["properties"],
                "num_generated": len(sub),
                "top_candidates": format_generation_records(sub, top_k=top_k_per_mol),
            }
        )

    return {
        "targets": normalized_targets,
        "output_csv": str(out_path.resolve()) if out_path is not None else None,
        "cache_hit": cache_hit,
        "elapsed_seconds": elapsed_s,
        "total_inputs": len(smiles_list),
        "processed_inputs": len(valid_inputs),
        "skipped_inputs": skipped,
        "total_generated": len(df),
        "per_molecule": per_molecule,
    }


def create_server(
    *,
    allow_file_output: bool = True,
    output_dir: Path | None = None,
    expose_local_paths: bool = True,
    locked_device: str | None = None,
) -> MCPServer:
    """Create and configure the DeepBioisostere MCPServer instance."""
    _configure_stderr_logging()
    effective_output_dir = output_dir if output_dir is not None else _env_output_dir()
    server = MCPServer(
        "DeepBioisostere",
        instructions=(
            "Autonomous bioisosteric replacement for multi-property optimization "
            "in drug design. Call list_supported_objectives first to check valid "
            "property combinations and warm_generators_loaded, inspect_molecule to "
            "view baseline properties and replaceable BRICS fragments, and "
            "suggest_bioisosteres to propose analogs with target property shifts. "
            "UX note: before the first suggest_bioisosteres or batch_optimize call "
            "for an objective combination not yet in warm_generators_loaded (such as "
            "after restarting a stdio client), briefly inform the user that loading "
            "the ~713 MB fragment library and model checkpoint into memory takes "
            "~20-30 seconds on CPU (plus a one-time Hugging Face download if not "
            "cached locally), while subsequent calls for the same objective "
            "combination in the same session reuse the warm cache (~0.1-1s)."
        ),
    )

    @server.tool()
    def list_supported_objectives() -> dict[str, Any]:
        """List supported property targets (7 trained combinations) and server cache state."""
        return list_supported_objectives_impl(expose_local_paths=expose_local_paths)

    @server.tool()
    def inspect_molecule(smiles: str) -> dict[str, Any]:
        """Validate a SMILES or resolve a drug name / ChEMBL ID, compute baseline logP/MW/QED/SA, and list replaceable BRICS fragments."""
        return inspect_molecule_impl(smiles)

    @server.tool()
    def suggest_bioisosteres(
        smiles: str,
        targets: dict[str, float],
        num_samples: int = 20,
        top_k: int = 10,
        leaving_frag: str | None = None,
        atom_idx: int | None = None,
        device: str = "cpu",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate bioisosteric replacements for a molecule toward target property changes.

        Note: the first call for a given objective combination in a fresh session loads
        the ~713 MB fragment library and checkpoint (~20-30s on CPU); tell the user
        briefly before calling if that objective is not yet warm, as follow-up calls
        reuse the in-memory cache (~0.1-1s).

        Args:
            smiles: Input SMILES, drug/IUPAC name (e.g. 'ensitrelvir', 'imatinib'), or ChEMBL ID (e.g. 'CHEMBL5434005').
            targets: Mapping from property name ('logp', 'mw', 'qed', 'sa') to target delta,
                e.g. {'mw': 0, 'logp': -1} or {'qed': 0.1, 'sa': -1.0}.
            num_samples: Candidate replacements to sample before ranking (1-500, default 20).
            top_k: Maximum top-ranked candidates returned in JSON (1-200, default 10).
            leaving_frag: Optional leaving fragment SMILES from inspect_molecule to pin the site.
            atom_idx: Anchor atom index inside leaving_frag (required when leaving_frag is set).
            device: Torch device ('cpu' or 'cuda:0'; ignored when server locks device in HTTP mode).
            seed: Optional random seed for reproducible sampling.
        """
        return suggest_bioisosteres_impl(
            smiles=smiles,
            targets=targets,
            num_samples=num_samples,
            top_k=top_k,
            leaving_frag=leaving_frag,
            atom_idx=atom_idx,
            device=locked_device or device,
            seed=seed,
        )

    @server.tool()
    def batch_optimize(
        smiles_list: list[str],
        targets: dict[str, float],
        output_csv: str | None = None,
        num_samples: int = 50,
        top_k_per_mol: int = 5,
        device: str = "cpu",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Optimize multiple molecules, optionally write enriched results to CSV, and return top-k previews.

        In HTTP/remote mode, server-side CSV writes are disabled unless DEEPBIOISOSTERE_MCP_OUTPUT_DIR
        is configured; omit output_csv to receive structured JSON summaries directly.

        Note: the first call for a given objective combination in a fresh session loads
        the ~713 MB fragment library and checkpoint (~20-30s on CPU); tell the user
        briefly before calling if that objective is not yet warm.
        """
        return batch_optimize_impl(
            smiles_list=smiles_list,
            targets=targets,
            output_csv=output_csv,
            num_samples=num_samples,
            top_k_per_mol=top_k_per_mol,
            device=locked_device or device,
            seed=seed,
            allow_file_output=allow_file_output,
            output_dir=effective_output_dir,
        )

    return server


mcp = create_server()


def run_server(
    *, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000
) -> None:
    """Run the DeepBioisostere MCP server over stdio or streamable-http."""
    if transport == "stdio":
        mcp.run(transport="stdio")
    elif transport == "streamable-http":
        output_dir = _env_output_dir()
        locked_device = os.environ.get("DEEPBIOISOSTERE_DEVICE") or None
        http_server = create_server(
            allow_file_output=output_dir is not None,
            output_dir=output_dir,
            expose_local_paths=False,
            locked_device=locked_device,
        )
        http_server.run(transport="streamable-http", host=host, port=port)
    else:
        raise ValueError(
            f"Unsupported transport {transport!r}. Choose 'stdio' or 'streamable-http'."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="deepbioisostere-mcp",
        description="Run the DeepBioisostere MCP server for AI agents.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind when using streamable-http (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind when using streamable-http (default: 8000).",
    )
    args = parser.parse_args()
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
