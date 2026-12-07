"""MCP server exposing DeepBioisostere to AI agents.

Keeps loaded checkpoints and the 140,096-fragment library warm in memory across
tool calls so iterative medicinal chemistry loops avoid reloading ~713 MB of
fragment features on every invocation.

Install optional dependencies with::

    pip install "deepbioisostere[mcp]"

Run locally over stdio (Antigravity, Codex, Claude Desktop, Claude Code)::

    deepbioisostere-mcp
"""

from __future__ import annotations

import argparse
import gc
import hmac
import logging
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .assets import (
    AVAILABLE_PROPERTY_SETS,
    VALID_PROPERTIES,
    AssetError,
    default_cache_dir,
    hf_repo_id,
)

_mcp_import_error: ImportError | None = None
try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError as exc:  # pragma: no cover - optional extra
    _mcp_import_error = exc
    MCPServer = None  # type: ignore[assignment,misc]
    ToolError = RuntimeError  # type: ignore[assignment,misc]
    TransportSecuritySettings = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    import pandas as pd

    from .generate import Generator

ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]

__all__ = [
    "build_transport_security",
    "create_server",
    "main",
    "mcp",
    "run_server",
    "wrap_bearer_auth",
]

_logger = logging.getLogger("deepbioisostere.mcp")
_CACHE_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_INFERENCE_SLOTS = threading.BoundedSemaphore(4)
_INSPECT_SLOTS = threading.BoundedSemaphore(16)
_GENERATOR_CACHE: OrderedDict[tuple[tuple[str, ...], str, str, bool], Generator] = (
    OrderedDict()
)

MAX_NUM_SAMPLES = 500
MAX_TOP_K = 200
MAX_BATCH_SIZE = 100
MAX_BATCH_TOTAL_SAMPLES = 2000
MAX_BATCH_TOTAL_SITES = 500
MAX_SEED = 2**32 - 1
VALID_FRAG_TYPES = ("all", "train", "val", "test")
_DEVICE_RE = re.compile(r"^(?:cpu|mps|cuda(?::\d+)?)$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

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


def _require_mcp() -> None:
    if _mcp_import_error is not None:
        raise ImportError(
            "MCP dependencies are not installed. "
            'Install them with: pip install "deepbioisostere[mcp]"'
        ) from _mcp_import_error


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


def _validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer between 0 and 4294967295.")
    if seed < 0 or seed > MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}, got {seed}.")
    return seed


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


def _default_http_device() -> str:
    return os.environ.get("DEEPBIOISOSTERE_DEVICE", "").strip() or "cpu"


def _resolve_output_csv(
    output_csv: str | None, *, allow_file_output: bool
) -> Path | None:
    """Validate an optional local CSV write path; HTTP mode disables server file writes."""
    cleaned = (output_csv or "").strip()
    if not cleaned:
        return None
    if "\x00" in cleaned:
        raise ValueError("output_csv must not contain NUL bytes.")
    if not allow_file_output:
        raise ValueError(
            "Server-side output_csv writes are disabled in HTTP mode; "
            "omit output_csv to receive JSON summaries."
        )
    if os.environ.get("DEEPBIOISOSTERE_MCP_OUTPUT_DIR", "").strip():
        raise ValueError(
            "DEEPBIOISOSTERE_MCP_OUTPUT_DIR was removed in v1.2.1; unset it to allow "
            "local stdio CSV writes or omit output_csv to receive JSON summaries."
        )

    candidate = Path(cleaned).expanduser()
    if candidate.name in ("", ".", "..") or candidate.suffix.lower() != ".csv":
        raise ValueError("output_csv must name a '.csv' file.")

    # Resolve only the parent so final-component symlinks stay intact for O_NOFOLLOW.
    target = candidate.parent.resolve() / candidate.name
    if target.is_symlink():
        raise ValueError("output_csv must not be a symbolic link.")
    if target.is_dir():
        raise ValueError("output_csv points to an existing directory.")
    existing_parent = next((a for a in target.parents if a.exists()), None)
    if existing_parent is not None and not existing_parent.is_dir():
        raise ValueError("output_csv parent path points to a non-directory file.")
    return target


def _write_csv_safely(df: pd.DataFrame, out_path: Path) -> None:
    """Write a local CSV file without following a final symbolic link."""
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(out_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            df.to_csv(handle, index=False)
    except OSError as exc:
        _logger.warning("Failed to write output_csv %s: %s", out_path, exc)
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"Unable to write output_csv ({reason}).") from None


def _evict_oldest_generators(max_cached: int) -> None:
    """Evict cached generators before allocating a new one to avoid 2x peak RAM/VRAM."""
    evicted_cuda = False
    with _CACHE_LOCK:
        while len(_GENERATOR_CACHE) >= max_cached:
            evicted_key, evicted_gen = _GENERATOR_CACHE.popitem(last=False)
            if evicted_key[1].startswith("cuda"):
                evicted_cuda = True
            del evicted_gen
    gc.collect()
    if evicted_cuda:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_warm_generator(
    properties: tuple[str, ...],
    *,
    device: str = "cpu",
    new_frag_type: str = "all",
    ablation: bool = False,
) -> Generator:
    """Return a cached Generator for the requested checkpoint, loading on first use."""
    key = (properties, device, new_frag_type, ablation)
    with _CACHE_LOCK:
        if key in _GENERATOR_CACHE:
            _GENERATOR_CACHE.move_to_end(key)
            return _GENERATOR_CACHE[key]

    _evict_oldest_generators(_max_cached_generators())

    from .conditioning import Conditioner
    from .generate import Generator
    from .model import DeepBioisostere

    _logger.info(
        "Loading checkpoint (%s) and fragment library on %s (cached for future calls)...",
        ",".join(properties),
        device,
    )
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
    with _CACHE_LOCK:
        _GENERATOR_CACHE[key] = generator
    return generator


def _run_locked_generation(
    properties: tuple[str, ...],
    *,
    device: str,
    new_frag_type: str,
    num_samples: int,
    seed: int | None,
    run_fn: Callable[[Generator], pd.DataFrame],
) -> tuple[pd.DataFrame, bool, float]:
    """Run model generation under _INFERENCE_LOCK with warm-cache telemetry."""
    from .utils import set_seed

    t0 = time.perf_counter()
    with _INFERENCE_LOCK:
        with _CACHE_LOCK:
            cache_hit = (properties, device, new_frag_type, False) in _GENERATOR_CACHE
        generator = _get_warm_generator(
            properties, device=device, new_frag_type=new_frag_type
        )
        generator.num_sample_each_mol = num_samples
        if seed is not None:
            set_seed(seed)
        df = run_fn(generator)
    return df, cache_hit, round(time.perf_counter() - t0, 2)


def _prepare_batch_inputs(
    smiles_list: list[str], *, resolve_name: bool
) -> tuple[list[tuple[int, dict[str, Any]]], list[dict[str, Any]]]:
    """Inspect a batch of inputs, enforcing the replaceable-site budget."""
    from .inspect import inspect_molecule

    valid_inputs: list[tuple[int, dict[str, Any]]] = []
    skipped: list[dict[str, Any]] = []
    total_sites = 0
    for orig_idx, smi in enumerate(smiles_list):
        try:
            info = inspect_molecule(smi, allow_name_lookup=resolve_name)
        except ValueError as exc:
            skipped.append(
                {"input_index": orig_idx, "query": smi, "smiles": smi, "reason": str(exc)}
            )
            continue
        if not info["can_modify"]:
            skipped.append(
                {
                    "input_index": orig_idx,
                    "query": smi,
                    "smiles": smi,
                    "reason": info["reason"],
                }
            )
            continue
        total_sites += info["num_replaceable_fragments"]
        if total_sites > MAX_BATCH_TOTAL_SITES:
            raise ValueError(
                f"Batch exceeds maximum replaceable-site budget ({MAX_BATCH_TOTAL_SITES}); "
                "split into smaller batches."
            )
        valid_inputs.append((orig_idx, info))

    if not valid_inputs:
        raise ValueError("No valid modifiable molecules in smiles_list.")
    return valid_inputs, skipped


def list_supported_objectives_impl(*, expose_local_paths: bool = True) -> dict[str, Any]:
    """Return supported property combinations, delta guidance, and cache status."""
    from . import __version__

    with _CACHE_LOCK:
        cache_keys = list(_GENERATOR_CACHE.keys())

    warm_entries = (
        [
            {"properties": list(k[0]), "device": k[1], "new_frag_type": k[2]}
            for k in cache_keys
        ]
        if expose_local_paths
        else [{"properties": list(k[0])} for k in cache_keys]
    )
    payload: dict[str, Any] = {
        "package_version": __version__,
        "properties": PROPERTY_DESCRIPTIONS,
        "supported_combinations": [list(combo) for combo in AVAILABLE_PROPERTY_SETS],
        "warm_generators_loaded": warm_entries,
        "huggingface_repo": hf_repo_id(),
    }
    if expose_local_paths:
        payload["cache_directory"] = str(default_cache_dir())
    return payload


def inspect_molecule_impl(
    smiles: str, *, resolve_name: bool = False
) -> dict[str, Any]:
    """Inspect a molecule's baseline properties and replaceable BRICS fragments."""
    from .inspect import inspect_molecule

    if not _INSPECT_SLOTS.acquire(blocking=False):
        raise ValueError(
            "Server is busy handling molecule inspection requests; please retry shortly."
        )
    try:
        return inspect_molecule(smiles, allow_name_lookup=resolve_name)
    finally:
        _INSPECT_SLOTS.release()


def _validate_sample_bounds(num_samples: int, top_k: int, *, top_k_name: str = "top_k") -> None:
    if num_samples < 1 or num_samples > MAX_NUM_SAMPLES:
        raise ValueError(f"num_samples must be between 1 and {MAX_NUM_SAMPLES}.")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ValueError(f"{top_k_name} must be between 1 and {MAX_TOP_K}.")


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
    resolve_name: bool = False,
) -> dict[str, Any]:
    """Run autonomous or pinned-fragment bioisosteric replacement for one molecule."""
    _validate_sample_bounds(num_samples, top_k)
    if (leaving_frag is None) != (atom_idx is None):
        raise ValueError("leaving_frag and atom_idx must both be provided or both None.")

    normalized_targets = _validate_targets(targets)
    seed = _validate_seed(seed)
    device = _validate_device(device)
    new_frag_type = _validate_frag_type(new_frag_type)
    properties = tuple(sorted(normalized_targets))

    from .inspect import (
        format_generation_records,
        inspect_molecule,
        validate_leaving_fragment,
    )

    if not _INFERENCE_SLOTS.acquire(blocking=False):
        raise ValueError(
            "Server is busy processing other generation requests; please retry shortly."
        )
    try:
        mol_info = inspect_molecule(smiles, allow_name_lookup=resolve_name)
        if not mol_info["can_modify"]:
            raise ValueError(f"Cannot modify {smiles!r}: {mol_info['reason']}")

        resolved_smi = mol_info["smiles"]
        pinned_frag = leaving_frag.strip() if leaving_frag is not None else None
        if pinned_frag is not None and atom_idx is not None:
            validate_leaving_fragment(resolved_smi, pinned_frag, atom_idx)

            def _run(gen: Generator) -> pd.DataFrame:
                return gen.generate_with_leaving_frag(
                    [(resolved_smi, pinned_frag, int(atom_idx), dict(normalized_targets))]
                )
        else:
            if mol_info["num_replaceable_fragments"] > MAX_BATCH_TOTAL_SITES:
                raise ValueError(
                    f"Molecule has {mol_info['num_replaceable_fragments']} replaceable sites, "
                    f"exceeding the autonomous scoring limit ({MAX_BATCH_TOTAL_SITES}); "
                    "pin a specific site with leaving_frag and atom_idx."
                )

            def _run(gen: Generator) -> pd.DataFrame:
                return gen.generate([(resolved_smi, dict(normalized_targets))])

        df, cache_hit, elapsed_s = _run_locked_generation(
            properties,
            device=device,
            new_frag_type=new_frag_type,
            num_samples=num_samples,
            seed=seed,
            run_fn=_run,
        )
    finally:
        _INFERENCE_SLOTS.release()

    payload: dict[str, Any] = {
        "input": {
            "query": mol_info["query"],
            "smiles": mol_info["smiles"],
            "canonical_smiles": mol_info["canonical_smiles"],
            "resolved_from": mol_info["resolved_from"],
            "properties": mol_info["properties"],
        },
        "targets": normalized_targets,
        "mode": "pinned_leaving_fragment" if pinned_frag else "autonomous",
        "cache_hit": cache_hit,
        "elapsed_seconds": elapsed_s,
        "num_generated": len(df),
        "candidates": format_generation_records(df, top_k=top_k),
    }
    if pinned_frag is not None and atom_idx is not None:
        payload["leaving_fragment"] = pinned_frag
        payload["atom_idx"] = int(atom_idx)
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
    resolve_name: bool = False,
    *,
    allow_file_output: bool = True,
    expose_local_paths: bool = True,
) -> dict[str, Any]:
    """Optimize a batch of molecules, optionally write a local CSV, and return compact summaries."""
    if not smiles_list:
        raise ValueError("smiles_list must not be empty.")
    if len(smiles_list) > MAX_BATCH_SIZE:
        raise ValueError(f"smiles_list must contain at most {MAX_BATCH_SIZE} molecules.")
    _validate_sample_bounds(num_samples, top_k_per_mol, top_k_name="top_k_per_mol")
    if len(smiles_list) * num_samples > MAX_BATCH_TOTAL_SAMPLES:
        raise ValueError(
            f"Total batch work (len(smiles_list) * num_samples) must be <= {MAX_BATCH_TOTAL_SAMPLES}."
        )

    normalized_targets = _validate_targets(targets)
    seed = _validate_seed(seed)
    device = _validate_device(device)
    new_frag_type = _validate_frag_type(new_frag_type)
    out_path = _resolve_output_csv(output_csv, allow_file_output=allow_file_output)
    properties = tuple(sorted(normalized_targets))

    from .inspect import enrich_with_deltas, format_generation_records

    if not _INFERENCE_SLOTS.acquire(blocking=False):
        raise ValueError(
            "Server is busy processing other generation requests; please retry shortly."
        )
    try:
        valid_inputs, skipped = _prepare_batch_inputs(
            smiles_list, resolve_name=resolve_name
        )
        batch_args = [
            (item["smiles"], dict(normalized_targets)) for _, item in valid_inputs
        ]
        df, cache_hit, elapsed_s = _run_locked_generation(
            properties,
            device=device,
            new_frag_type=new_frag_type,
            num_samples=num_samples,
            seed=seed,
            run_fn=lambda gen: gen.generate(batch_args),
        )
    finally:
        _INFERENCE_SLOTS.release()

    if out_path is not None:
        enriched = enrich_with_deltas(df)
        if not enriched.empty and "INPUT-MOL-IDX" in enriched.columns:
            idx_map = {
                gen_idx: orig_idx
                for gen_idx, (orig_idx, _) in enumerate(valid_inputs)
            }
            enriched["INPUT-MOL-IDX"] = enriched["INPUT-MOL-IDX"].map(idx_map)
        _write_csv_safely(enriched, out_path)

    per_molecule: list[dict[str, Any]] = []
    for gen_idx, (orig_idx, item) in enumerate(valid_inputs):
        sub = df[df["INPUT-MOL-IDX"] == gen_idx] if not df.empty else df
        per_molecule.append(
            {
                "input_index": orig_idx,
                "query": item["query"],
                "input_smiles": item["smiles"],
                "baseline_properties": item["properties"],
                "num_generated": len(sub),
                "top_candidates": format_generation_records(sub, top_k=top_k_per_mol),
            }
        )

    reported_csv = (
        (str(out_path) if expose_local_paths else out_path.name)
        if out_path is not None
        else None
    )
    return {
        "targets": normalized_targets,
        "output_csv": reported_csv,
        "cache_hit": cache_hit,
        "elapsed_seconds": elapsed_s,
        "total_inputs": len(smiles_list),
        "processed_inputs": len(valid_inputs),
        "skipped_inputs": skipped,
        "total_generated": len(df),
        "per_molecule": per_molecule,
    }


def build_transport_security(host: str) -> TransportSecuritySettings | None:
    """Return MCP TransportSecuritySettings for Streamable HTTP based on host and env vars."""
    _require_mcp()
    allowed_hosts = [
        h.strip()
        for h in os.environ.get("DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    ]
    allowed_origins = [
        o.strip()
        for o in os.environ.get("DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ]

    if allowed_hosts or allowed_origins:
        if not allowed_hosts:
            if host in _LOOPBACK_HOSTS:
                allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
            else:
                raise ValueError(
                    "DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS must be set when "
                    "DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS is configured on a non-loopback host."
                )
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )

    if host in _LOOPBACK_HOSTS:
        # Let MCP 2.x auto-enable its strict loopback allowlists.
        return None

    _logger.warning(
        "Streamable HTTP bound to non-loopback host %r without DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS. "
        "Set DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS / DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS and "
        "DEEPBIOISOSTERE_MCP_API_KEY (or deploy behind an authenticating reverse proxy).",
        host,
    )
    return None


class _BearerAuthASGI:
    """Callable ASGI app wrapper enforcing constant-time Bearer token auth."""

    def __init__(self, asgi_app: ASGIApp, api_key: str) -> None:
        self._app = asgi_app
        self._expected = f"Bearer {api_key}".encode()

    async def __call__(
        self, scope: dict[str, Any], receive: ASGIReceive, send: ASGISend
    ) -> None:
        if scope.get("type") == "http":
            auth_val = b""
            for key, val in scope.get("headers") or ():
                if key.lower() == b"authorization":
                    auth_val = val
                    break
            if not hmac.compare_digest(auth_val, self._expected):
                body = b'{"detail":"Unauthorized"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b"Bearer"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self._app(scope, receive, send)


def wrap_bearer_auth(asgi_app: ASGIApp, api_key: str | None) -> ASGIApp:
    """Wrap an ASGI app with constant-time Bearer token authentication when api_key is set."""
    if not api_key:
        return asgi_app
    return _BearerAuthASGI(asgi_app, api_key)


def create_server(
    *,
    allow_file_output: bool = False,
    expose_local_paths: bool = False,
    locked_device: str | None = None,
) -> MCPServer:
    """Create and configure a DeepBioisostere MCPServer instance."""
    _require_mcp()
    _configure_stderr_logging()
    validated_locked_device = (
        _validate_device(locked_device) if locked_device is not None else None
    )

    server = MCPServer(
        "DeepBioisostere",
        instructions=(
            "Autonomous bioisosteric replacement for multi-property optimization "
            "in drug design. Call list_supported_objectives first to check valid "
            "property combinations and warm_generators_loaded, inspect_molecule to "
            "view baseline properties and replaceable BRICS fragments (use only "
            "entries with pinnable=true when pinning a site), and suggest_bioisosteres "
            "to propose analogs with target property shifts. SMILES inputs are parsed "
            "locally by default with zero outbound lookups; pass resolve_name=true "
            "only when resolving a public drug name or ChEMBL ID. "
            "UX note: before the first suggest_bioisosteres or batch_optimize call "
            "for an objective combination not yet in warm_generators_loaded (such as "
            "after restarting a stdio client), briefly inform the user that loading "
            "the ~713 MB fragment library and model checkpoint into memory takes "
            "~20-30 seconds on CPU (plus a one-time Hugging Face download if not "
            "cached locally), while follow-up calls in the same session reuse the "
            "warm cache (~0.1 s for site-pinned queries, ~5-10 s for autonomous "
            "full-library scoring on CPU)."
        ),
    )

    @server.tool()
    def list_supported_objectives() -> dict[str, Any]:
        """List supported property targets (7 trained combinations) and server cache state."""
        return list_supported_objectives_impl(expose_local_paths=expose_local_paths)

    @server.tool()
    def inspect_molecule(smiles: str, resolve_name: bool = False) -> dict[str, Any]:
        """Validate a SMILES locally (or resolve a public drug name / ChEMBL ID when resolve_name=True), compute baseline logP/MW/QED/SA, and list replaceable BRICS fragments."""
        try:
            return inspect_molecule_impl(smiles, resolve_name=resolve_name)
        except (ValueError, AssetError) as exc:
            raise ToolError(str(exc)) from None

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
        resolve_name: bool = False,
    ) -> dict[str, Any]:
        """Generate bioisosteric replacements for a molecule toward target property changes.

        Note: the first call for a given objective combination in a fresh session loads
        the ~713 MB fragment library and checkpoint (~20-30s on CPU); tell the user
        briefly before calling if that objective is not yet warm, as follow-up calls
        reuse the in-memory cache (~0.1s site-pinned, ~5-10s autonomous on CPU).

        Args:
            smiles: Input SMILES (parsed locally by default). Set resolve_name=True to look up a public drug name or ChEMBL ID.
            targets: Mapping from property name ('logp', 'mw', 'qed', 'sa') to finite target delta,
                e.g. {'mw': 0, 'logp': -1} or {'qed': 0.1, 'sa': -1.0}.
            num_samples: Candidate replacements to sample before ranking (1-500, default 20).
            top_k: Maximum top-ranked candidates returned in JSON (1-200, default 10).
            leaving_frag: Optional leaving fragment SMILES from inspect_molecule (must have pinnable=true).
            atom_idx: Anchor atom index inside leaving_frag (required when leaving_frag is set).
            device: Torch device ('cpu', 'mps', or 'cuda:0'; locked to server device in HTTP mode).
            seed: Optional random seed (0 to 4294967295) for reproducible sampling.
            resolve_name: Set True to allow public PubChem/ChEMBL lookup for non-SMILES names (default False).
        """
        try:
            return suggest_bioisosteres_impl(
                smiles=smiles,
                targets=targets,
                num_samples=num_samples,
                top_k=top_k,
                leaving_frag=leaving_frag,
                atom_idx=atom_idx,
                device=validated_locked_device or device,
                seed=seed,
                resolve_name=resolve_name,
            )
        except (ValueError, AssetError) as exc:
            raise ToolError(str(exc)) from None

    @server.tool()
    def batch_optimize(
        smiles_list: list[str],
        targets: dict[str, float],
        output_csv: str | None = None,
        num_samples: int = 50,
        top_k_per_mol: int = 5,
        device: str = "cpu",
        seed: int | None = None,
        resolve_name: bool = False,
    ) -> dict[str, Any]:
        """Optimize multiple molecules (up to 100 inputs, total samples <= 2000, total replaceable sites <= 500), optionally write enriched results to a local .csv file in stdio mode, and return top-k previews.

        In HTTP/remote mode, server-side CSV writes are disabled; omit output_csv to receive structured JSON summaries directly.

        Note: the first call for a given objective combination in a fresh session loads
        the ~713 MB fragment library and checkpoint (~20-30s on CPU); tell the user
        briefly before calling if that objective is not yet warm.
        """
        try:
            return batch_optimize_impl(
                smiles_list=smiles_list,
                targets=targets,
                output_csv=output_csv,
                num_samples=num_samples,
                top_k_per_mol=top_k_per_mol,
                device=validated_locked_device or device,
                seed=seed,
                resolve_name=resolve_name,
                allow_file_output=allow_file_output,
                expose_local_paths=expose_local_paths,
            )
        except (ValueError, AssetError) as exc:
            raise ToolError(str(exc)) from None

    return server


# Safe-by-default singleton for ASGI/HTTP importers; stdio mode constructs a local server in run_server().
mcp = (
    create_server(
        allow_file_output=False,
        expose_local_paths=False,
        locked_device="cpu",
    )
    if _mcp_import_error is None
    else None
)


def run_server(
    *, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000
) -> None:
    """Run the DeepBioisostere MCP server over stdio or streamable-http."""
    _require_mcp()
    if transport == "stdio":
        stdio_server = create_server(
            allow_file_output=True,
            expose_local_paths=True,
            locked_device=None,
        )
        stdio_server.run(transport="stdio")
    elif transport == "streamable-http":
        import uvicorn

        http_server = create_server(
            allow_file_output=False,
            expose_local_paths=False,
            locked_device=_default_http_device(),
        )
        transport_security = build_transport_security(host)
        starlette_app = http_server.streamable_http_app(
            streamable_http_path="/mcp",
            host=host,
            transport_security=transport_security,
        )
        api_key = os.environ.get("DEEPBIOISOSTERE_MCP_API_KEY", "").strip() or None
        uvicorn.run(wrap_bearer_auth(starlette_app, api_key), host=host, port=port)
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
    try:
        run_server(transport=args.transport, host=args.host, port=args.port)
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
