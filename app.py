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

import gradio as gr
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI
from rdkit import Chem
from rdkit.Chem import Draw

from deepbioisostere.assets import AVAILABLE_PROPERTY_SETS
from deepbioisostere.inspect import inspect_molecule as _inspect_molecule
from deepbioisostere.mcp_server import mcp as _mcp_server
from deepbioisostere.mcp_server import suggest_bioisosteres_impl

DEFAULT_SMILES = "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c1"
OBJECTIVE_LABELS = [" + ".join(combo) for combo in AVAILABLE_PROPERTY_SETS]


def _default_device() -> str:
    if env_device := os.environ.get("DEEPBIOISOSTERE_DEVICE"):
        return env_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _draw_mol_image(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=(360, 260))


def _draw_candidates_grid(candidates: list[dict[str, Any]]):
    mols = []
    legends = []
    for idx, cand in enumerate(candidates[:12], start=1):
        mol = Chem.MolFromSmiles(cand["smiles"])
        if mol is None:
            continue
        d = cand["deltas"]
        mols.append(mol)
        legends.append(
            f"#{idx} p={cand['probability']:.3f} | "
            f"dLogP={d['logp']:+.2f} dMW={d['mw']:+.1f} "
            f"dQED={d['qed']:+.2f} dSA={d['sa']:+.2f}"
        )
    if not mols:
        return None
    return Draw.MolsToGridImage(
        mols, molsPerRow=3, subImgSize=(320, 240), legends=legends
    )


def inspect_compound(smiles: str | None) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Validate a SMILES string, compute baseline properties, and list replaceable BRICS fragments."""
    cleaned = (smiles or "").strip()
    if not cleaned:
        raise gr.Error("Please enter a SMILES string.")
    try:
        info = _inspect_molecule(cleaned)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None

    img = _draw_mol_image(info["canonical_smiles"])
    frag_rows = [
        {
            "fragment_smiles": f["fragment_smiles"],
            "anchor_atom_idx": f["anchor_atom_idx"],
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
    num_samples: int = 20,
    top_k: int = 9,
    leaving_frag: str | None = "",
    atom_idx_text: str | None = "",
    seed_text: str | None = "",
) -> tuple[Any, pd.DataFrame, str]:
    """Generate bioisosteric analogs toward the selected property objective and target deltas."""
    cleaned_smiles = (smiles or "").strip()
    if not cleaned_smiles:
        raise gr.Error("Please enter an input SMILES string.")
    if not objective:
        raise gr.Error("Please select a property objective.")
    if delta_1 is None:
        raise gr.Error("Please enter Target delta 1.")

    props = [p.strip().lower() for p in objective.split("+") if p.strip()]
    targets: dict[str, float] = {props[0]: float(delta_1)}
    if len(props) > 1:
        targets[props[1]] = 0.0 if delta_2 is None else float(delta_2)

    # Gradio 6 sends None for untouched empty Textbox inputs inside an Accordion.
    pinned_frag = (leaving_frag or "").strip() or None
    raw_atom_idx = (atom_idx_text or "").strip()
    raw_seed = (seed_text or "").strip()
    try:
        pinned_idx = int(raw_atom_idx) if raw_atom_idx else None
    except ValueError:
        raise gr.Error(f"Anchor atom index must be an integer, got {raw_atom_idx!r}.") from None
    try:
        seed = int(raw_seed) if raw_seed else None
    except ValueError:
        raise gr.Error(f"Random seed must be an integer, got {raw_seed!r}.") from None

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
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from None

    candidates = result["candidates"]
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
    return grid, pd.DataFrame(rows), json.dumps(result, indent=2)


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks browser UI."""
    with gr.Blocks(title="DeepBioisostere") as demo:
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
                        label="Input SMILES", value=DEFAULT_SMILES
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
                    grid_out = gr.Image(label="Top proposed analogs", type="pil")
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
                ],
                outputs=[grid_out, table_out, json_out],
                api_name="suggest_bioisosteres",
            )

        with gr.Tab("Inspect Molecule & BRICS Fragments"):
            with gr.Row():
                inspect_smiles_in = gr.Textbox(
                    label="Input SMILES", value=DEFAULT_SMILES
                )
                inspect_btn = gr.Button("Inspect Molecule", variant="secondary")
            with gr.Row():
                mol_img_out = gr.Image(label="2D structure", type="pil")
                inspect_json_out = gr.JSON(label="Baseline properties & metadata")
            frags_out = gr.Dataframe(label="Replaceable BRICS fragments")

            inspect_btn.click(
                fn=inspect_compound,
                inputs=[inspect_smiles_in],
                outputs=[mol_img_out, inspect_json_out, frags_out],
                api_name="inspect_molecule",
            )

    return demo


def build_app() -> FastAPI:
    """Create a FastAPI app serving Gradio UI at ``/`` and MCP 2.x HTTP at ``/mcp``."""
    mcp_http = _mcp_server.streamable_http_app(streamable_http_path="/")

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with _mcp_server.session_manager.run():
            yield

    fastapi_app = FastAPI(title="DeepBioisostere", lifespan=lifespan)
    fastapi_app.mount("/mcp", mcp_http)
    demo = build_demo()
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


if __name__ == "__main__":
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    print(f"DeepBioisostere UI  : http://{host}:{port}/")
    print(f"DeepBioisostere MCP : http://{host}:{port}/mcp")
    uvicorn.run(build_app(), host=host, port=port)
