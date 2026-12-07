"""Interactive Gradio web app + Remote MCP server for DeepBioisostere.

Serves the browser UI at ``/`` and a native MCP 2.x Streamable HTTP endpoint
at ``/mcp`` from one process sharing the same warm checkpoint/fragment cache.

Run locally::

    pip install "deepbioisostere[app]"
    python app.py
"""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any

# Keep Gradio analytics/telemetry disabled by default so offline and proprietary
# deployments do not phone home on startup.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI
from rdkit import Chem
from rdkit.Chem import Draw, FragmentMatcher
from starlette.routing import Route

from deepbioisostere.assets import AVAILABLE_PROPERTY_SETS, AssetError
from deepbioisostere.inspect import inspect_molecule as _inspect_molecule
from deepbioisostere.mcp_server import (
    build_transport_security,
    create_server,
    suggest_bioisosteres_impl,
    wrap_bearer_auth,
)

DEFAULT_SMILES = "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c1"
OBJECTIVE_LABELS = [" + ".join(combo) for combo in AVAILABLE_PROPERTY_SETS]

_LEAVING_COLOR = (0.68, 0.78, 1.0)
_INSERTING_COLOR = (1.0, 0.72, 0.72)


def _default_device() -> str:
    if env_device := os.environ.get("DEEPBIOISOSTERE_DEVICE", "").strip():
        return env_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _match_fragment_atoms_and_bonds(
    mol: Chem.Mol, frag_smi: str | None, *, anchor_atom_idx: int | None = None
) -> tuple[list[int], list[int]]:
    """Return (atom_indices, bond_indices) in ``mol`` matching a BRICS fragment SMILES."""
    if not frag_smi:
        return [], []
    frag_mol = Chem.MolFromSmiles(frag_smi)
    if frag_mol is None:
        return [], []

    for atom in frag_mol.GetAtoms():
        if atom.GetSymbol() == "*":
            atom.SetIsotope(0)
    clean_smi = Chem.MolToSmiles(frag_mol)
    clean_mol = Chem.MolFromSmiles(clean_smi)
    if clean_mol is None:
        return [], []

    dummy_idxs = {
        atom.GetIdx() for atom in clean_mol.GetAtoms() if atom.GetSymbol() == "*"
    }
    matched_atoms: list[int] = []
    matcher = FragmentMatcher.FragmentMatcher()
    matcher.Init(clean_smi)
    matches = matcher.GetMatches(mol)
    if matches:
        if anchor_atom_idx is not None:
            chosen = matches[0]
            for candidate in matches:
                if (
                    anchor_atom_idx in candidate
                    and candidate.index(anchor_atom_idx) not in dummy_idxs
                ):
                    chosen = candidate
                    break
            matched_atoms = sorted(
                atom_i for pos, atom_i in enumerate(chosen) if pos not in dummy_idxs
            )
        else:
            distinct_sets = {
                tuple(
                    sorted(
                        atom_i
                        for pos, atom_i in enumerate(candidate)
                        if pos not in dummy_idxs
                    )
                )
                for candidate in matches
            }
            if len(distinct_sets) == 1:
                matched_atoms = list(next(iter(distinct_sets)))
            else:
                return [], []

    if not matched_atoms:
        core = Chem.DeleteSubstructs(clean_mol, Chem.MolFromSmarts("[#0]"))
        if core is not None and core.GetNumAtoms() > 0:
            sub_matches = mol.GetSubstructMatches(core)
            distinct_sub = {tuple(sorted(m)) for m in sub_matches}
            if len(distinct_sub) == 1:
                matched_atoms = list(next(iter(distinct_sub)))

    atom_set = set(matched_atoms)
    matched_bonds = [
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in atom_set and bond.GetEndAtomIdx() in atom_set
    ]
    return matched_atoms, matched_bonds


def _draw_mol_image(
    smiles: str,
    *,
    highlight_frag: str | None = None,
    anchor_atom_idx: int | None = None,
    highlight_color: tuple[float, float, float] = _LEAVING_COLOR,
    legend: str = "",
):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    atoms, bonds = _match_fragment_atoms_and_bonds(
        mol, highlight_frag, anchor_atom_idx=anchor_atom_idx
    )
    opts = Draw.MolDrawOptions()
    opts.setHighlightColour(highlight_color)
    opts.fillHighlights = True
    return Draw.MolToImage(
        mol,
        size=(440, 260),
        legend=legend,
        highlightAtoms=atoms,
        highlightBonds=bonds,
        options=opts,
    )


def _draw_candidates_grid(candidates: list[dict[str, Any]]):
    mols = []
    legends = []
    hl_atoms: list[list[int]] = []
    hl_bonds: list[list[int]] = []
    for idx, cand in enumerate(candidates[:12], start=1):
        mol = Chem.MolFromSmiles(cand["smiles"])
        if mol is None:
            continue
        atoms, bonds = _match_fragment_atoms_and_bonds(
            mol, cand.get("inserting_fragment")
        )
        d = cand["deltas"]
        mols.append(mol)
        hl_atoms.append(atoms)
        hl_bonds.append(bonds)
        legends.append(
            f"#{idx} p={cand['probability']:.3f} | "
            f"dLogP={d['logp']:+.2f} dMW={d['mw']:+.1f} "
            f"dQED={d['qed']:+.2f} dSA={d['sa']:+.2f}"
        )
    if not mols:
        return None
    opts = Draw.MolDrawOptions()
    opts.setHighlightColour(_INSERTING_COLOR)
    opts.fillHighlights = True
    return Draw.MolsToGridImage(
        mols,
        molsPerRow=3,
        subImgSize=(340, 250),
        legends=legends,
        highlightAtomLists=hl_atoms,
        highlightBondLists=hl_bonds,
        drawOptions=opts,
    )


def inspect_compound(
    smiles: str | None, resolve_name: bool = False
) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Validate a SMILES string (or opt-in public name), compute baseline properties, and list replaceable BRICS fragments."""
    cleaned = (smiles or "").strip()
    if not cleaned:
        raise gr.Error("Please enter a SMILES string.")
    try:
        info = _inspect_molecule(cleaned, allow_name_lookup=bool(resolve_name))
    except (ValueError, AssetError) as exc:
        raise gr.Error(str(exc)) from None

    props = info["properties"]
    img = _draw_mol_image(
        info["smiles"],
        legend=(
            f"logP={props['logp']:.2f}  MW={props['mw']:.1f}  "
            f"QED={props['qed']:.2f}  SA={props['sa']:.2f}"
        ),
    )
    frag_rows = [
        {
            "fragment_smiles": f["fragment_smiles"],
            "anchor_atom_idx": f["anchor_atom_idx"],
            "pinnable": f["pinnable"],
            "num_heavy_atoms": f["num_heavy_atoms"],
            "num_attachments": f["num_attachments"],
        }
        for f in info.get("fragments", [])
    ]
    frag_df = pd.DataFrame(
        frag_rows,
        columns=[
            "fragment_smiles",
            "anchor_atom_idx",
            "pinnable",
            "num_heavy_atoms",
            "num_attachments",
        ],
    )
    return img, info, frag_df


def run_bioisosteric_replacement(
    smiles: str | None,
    objective: str | None,
    delta_1: float | None,
    delta_2: float | None,
    num_samples: int | None = 20,
    top_k: int | None = 9,
    leaving_frag: str | None = "",
    atom_idx_text: str | None = "",
    seed_text: str | None = "",
    resolve_name: bool = False,
) -> tuple[Any, str, Any, pd.DataFrame, str]:
    """Generate bioisosteric analogs toward the selected property objective and target deltas."""
    cleaned_smiles = (smiles or "").strip()
    if not cleaned_smiles:
        raise gr.Error("Please enter an input SMILES string.")
    if not objective:
        raise gr.Error("Please select a property objective.")
    if delta_1 is None:
        raise gr.Error("Please enter Target delta 1.")
    if num_samples is None or top_k is None:
        raise gr.Error("Please specify valid integer values for Samples and Top-k.")

    props = [p.strip().lower() for p in objective.split("+") if p.strip()]
    if not props:
        raise gr.Error(f"Invalid property objective: {objective!r}.")
    try:
        targets: dict[str, float] = {props[0]: float(delta_1)}
        if len(props) > 1:
            targets[props[1]] = 0.0 if delta_2 is None else float(delta_2)
    except (TypeError, ValueError):
        raise gr.Error("Target deltas must be valid numbers.") from None

    # Gradio 6 sends None for untouched empty Textbox inputs inside an Accordion.
    pinned_frag = (leaving_frag or "").strip() or None
    raw_atom_idx = (atom_idx_text or "").strip()
    raw_seed = (seed_text or "").strip()
    try:
        pinned_idx = int(raw_atom_idx) if raw_atom_idx else None
    except ValueError:
        raise gr.Error(
            f"Anchor atom index must be an integer, got {raw_atom_idx!r}."
        ) from None
    try:
        seed = int(raw_seed) if raw_seed else None
    except ValueError:
        raise gr.Error(
            f"Random seed must be an integer, got {raw_seed!r}."
        ) from None

    try:
        result = suggest_bioisosteres_impl(
            smiles=cleaned_smiles,
            targets=targets,
            num_samples=int(num_samples),
            top_k=int(top_k),
            leaving_frag=pinned_frag,
            atom_idx=pinned_idx,
            device=_default_device(),
            seed=seed,
            resolve_name=bool(resolve_name),
        )
    except (ValueError, AssetError) as exc:
        raise gr.Error(str(exc)) from None

    candidates = result["candidates"]
    inp = result["input"]
    in_props = inp["properties"]

    # Highlight using the input SMILES atom order so pinned anchor_atom_idx matches exactly.
    hl_leaving = pinned_frag or (
        candidates[0]["leaving_fragment"] if candidates else None
    )
    leaving_note = (
        f"Pinned leaving fragment: `{pinned_frag}` (atom {pinned_idx})"
        if pinned_frag
        else (
            f"Top #1 replaced fragment (blue): `{hl_leaving}`"
            if hl_leaving
            else "No replacement fragment"
        )
    )
    input_img = _draw_mol_image(
        inp["smiles"],
        highlight_frag=hl_leaving,
        anchor_atom_idx=pinned_idx,
        highlight_color=_LEAVING_COLOR,
        legend=(
            f"Input | logP={in_props['logp']:.2f} MW={in_props['mw']:.1f} "
            f"QED={in_props['qed']:.2f} SA={in_props['sa']:.2f}"
        ),
    )
    resolved_line = (
        f"**Resolved from:** `{inp['resolved_from']}`  \n"
        if inp.get("resolved_from")
        else ""
    )
    input_summary_md = (
        f"{resolved_line}"
        f"**Input SMILES:** `{inp['canonical_smiles']}`\n\n"
        f"**Baseline:** `logP = {in_props['logp']:.3f}` · "
        f"`MW = {in_props['mw']:.2f}` · "
        f"`QED = {in_props['qed']:.3f}` · "
        f"`SA = {in_props['sa']:.3f}`\n\n"
        f"**Highlight guide:** Blue on input = replaced fragment ({leaving_note}); "
        f"Coral on analogs below = newly inserted bioisostere."
    )

    grid = _draw_candidates_grid(candidates)
    rows = [
        {
            "smiles": c["smiles"],
            "leaving_fragment": c["leaving_fragment"],
            "inserting_fragment": c["inserting_fragment"],
            "probability": c["probability"],
            "logP": c["properties"]["logp"],
            "dLogP": c["deltas"]["logp"],
            "MW": c["properties"]["mw"],
            "dMW": c["deltas"]["mw"],
            "QED": c["properties"]["qed"],
            "dQED": c["deltas"]["qed"],
            "SA": c["properties"]["sa"],
            "dSA": c["deltas"]["sa"],
        }
        for c in candidates
    ]
    return input_img, input_summary_md, grid, pd.DataFrame(rows), json.dumps(result, indent=2)


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks browser UI."""
    with gr.Blocks(title="DeepBioisostere", analytics_enabled=False) as demo:
        gr.Markdown(
            "# DeepBioisostere\n"
            "Autonomous bioisosteric replacement for multi-property optimization in drug design "
            "(*Nature Communications*, 2026). "
            "First generation loads the 140,096-fragment cache (~20-30s on CPU); subsequent runs reuse it in memory. "
            "Remote MCP endpoint is served at `/mcp`."
        )

        with gr.Tab("Bioisosteric Replacement"):
            with gr.Row():
                with gr.Column(scale=1):
                    smiles_in = gr.Textbox(
                        label="Input SMILES (or enable public name lookup below)",
                        value=DEFAULT_SMILES,
                        placeholder="e.g. Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c1",
                    )
                    resolve_name_in = gr.Checkbox(
                        label="Resolve public drug name / ChEMBL ID via PubChem/ChEMBL",
                        value=False,
                    )
                    gr.Examples(
                        examples=[
                            [DEFAULT_SMILES, False],
                            ["ensitrelvir", True],
                            ["CHEMBL5434005", True],
                            ["imatinib", True],
                        ],
                        inputs=[smiles_in, resolve_name_in],
                        label="Quick examples (SMILES local-only, or opt-in public name/ChEMBL lookup)",
                    )
                    objective_in = gr.Dropdown(
                        label="Property objective (published checkpoints)",
                        choices=OBJECTIVE_LABELS,
                        value="logp + mw",
                    )
                    with gr.Row():
                        delta1_in = gr.Number(
                            label="Target delta 1 (first property)", value=-1.0
                        )
                        delta2_in = gr.Number(
                            label="Target delta 2 (second property, if pair)", value=0.0
                        )
                    with gr.Row():
                        samples_in = gr.Slider(
                            5, 100, value=20, step=5, label="Samples to draw"
                        )
                        topk_in = gr.Slider(
                            1, 20, value=9, step=1, label="Top-k results"
                        )
                    with gr.Accordion(
                        "Optional: pin leaving fragment & seed", open=False
                    ):
                        leaving_in = gr.Textbox(
                            label="Leaving fragment SMILES (from Inspect tab)",
                            value="",
                            placeholder="[*]c1ccccn1",
                        )
                        atom_idx_in = gr.Textbox(
                            label="Anchor atom index", value="", placeholder="12"
                        )
                        seed_in = gr.Textbox(
                            label="Random seed", value="", placeholder="42"
                        )
                    run_btn = gr.Button("Generate Bioisosteres", variant="primary")

                with gr.Column(scale=2):
                    with gr.Row():
                        input_mol_out = gr.Image(
                            label="Input molecule (blue = replaced fragment)",
                            type="pil",
                        )
                        input_summary_out = gr.Markdown(
                            value="*Click **Generate Bioisosteres** to view the input structure, baseline properties, and highlighted bioisosteric replacements.*"
                        )
                    grid_out = gr.Image(
                        label="Top proposed analogs (coral = newly inserted bioisostere)",
                        type="pil",
                    )
                    table_out = gr.Dataframe(label="Generated analogs and deltas")
                    json_out = gr.Code(label="Structured JSON", language="json")

            run_btn.click(
                fn=run_bioisosteric_replacement,
                inputs=[
                    smiles_in,
                    objective_in,
                    delta1_in,
                    delta2_in,
                    samples_in,
                    topk_in,
                    leaving_in,
                    atom_idx_in,
                    seed_in,
                    resolve_name_in,
                ],
                outputs=[
                    input_mol_out,
                    input_summary_out,
                    grid_out,
                    table_out,
                    json_out,
                ],
                api_name="suggest_bioisosteres",
            )

        with gr.Tab("Inspect Molecule & BRICS Fragments"):
            with gr.Row():
                inspect_smiles_in = gr.Textbox(
                    label="Input SMILES (or enable public name lookup)",
                    value=DEFAULT_SMILES,
                    placeholder="e.g. Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c1",
                )
                inspect_resolve_in = gr.Checkbox(
                    label="Resolve public name / ChEMBL ID",
                    value=False,
                )
                inspect_btn = gr.Button("Inspect Molecule", variant="secondary")
            with gr.Row():
                mol_img_out = gr.Image(label="2D structure", type="pil")
                inspect_json_out = gr.JSON(label="Baseline properties & metadata")
            frags_out = gr.Dataframe(label="Replaceable BRICS fragments")

            inspect_btn.click(
                fn=inspect_compound,
                inputs=[inspect_smiles_in, inspect_resolve_in],
                outputs=[mol_img_out, inspect_json_out, frags_out],
                api_name="inspect_molecule",
            )

    return demo


def build_app(*, host: str = "127.0.0.1") -> FastAPI:
    """Create a FastAPI app serving Gradio UI at ``/`` and hardened MCP 2.x HTTP at ``/mcp``."""
    http_mcp = create_server(
        allow_file_output=False,
        expose_local_paths=False,
        locked_device=_default_device(),
    )
    transport_security = build_transport_security(host)
    mcp_http = http_mcp.streamable_http_app(
        streamable_http_path="/mcp",
        host=host,
        transport_security=transport_security,
    )
    api_key = os.environ.get("DEEPBIOISOSTERE_MCP_API_KEY", "").strip() or None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with http_mcp.session_manager.run():
            yield

    fastapi_app = FastAPI(title="DeepBioisostere", lifespan=lifespan)
    # Register exact /mcp and /mcp/ ASGI routes ahead of Gradio's root "/" mount
    # so slashless POST /mcp is never intercepted with 404 by Gradio.
    mcp_endpoint = wrap_bearer_auth(mcp_http.routes[0].endpoint, api_key)
    fastapi_app.router.routes.append(Route("/mcp", endpoint=mcp_endpoint))
    fastapi_app.router.routes.append(Route("/mcp/", endpoint=mcp_endpoint))
    demo = build_demo()
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


if __name__ == "__main__":
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    print(f"DeepBioisostere UI  : http://{host}:{port}/")
    print(f"DeepBioisostere MCP : http://{host}:{port}/mcp")
    uvicorn.run(build_app(host=host), host=host, port=port)
