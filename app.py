"""Interactive Gradio web app + Remote MCP server for DeepBioisostere.

Deploy directly to Hugging Face Spaces (CPU Upgrade / ZeroGPU) or Modal.
Launching with ``mcp_server=True`` exposes the inspection and bioisosteric
replacement functions to both human chemists (browser UI) and AI agents
(Remote MCP over SSE / Streamable HTTP) from a single deployment.

Run locally::

    pip install "deepbioisostere[app]"
    python app.py
"""

from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Draw

from deepbioisostere.assets import AVAILABLE_PROPERTY_SETS
from deepbioisostere.inspect import inspect_molecule as _inspect_molecule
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


def inspect_compound(smiles: str) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Validate a SMILES string, compute baseline properties, and list replaceable BRICS fragments."""
    info = _inspect_molecule(smiles.strip())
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
    smiles: str,
    objective: str,
    delta_1: float,
    delta_2: float,
    num_samples: int = 20,
    top_k: int = 9,
    leaving_frag: str = "",
    atom_idx_text: str = "",
    seed_text: str = "",
) -> tuple[Any, pd.DataFrame, str]:
    """Generate bioisosteric analogs toward the selected property objective and target deltas."""
    props = [p.strip().lower() for p in objective.split("+") if p.strip()]
    targets: dict[str, float] = {props[0]: float(delta_1)}
    if len(props) > 1:
        targets[props[1]] = float(delta_2)

    pinned_frag = leaving_frag.strip() or None
    pinned_idx = int(atom_idx_text.strip()) if atom_idx_text.strip() else None
    seed = int(seed_text.strip()) if seed_text.strip() else None

    result = suggest_bioisosteres_impl(
        smiles=smiles.strip(),
        targets=targets,
        num_samples=int(num_samples),
        top_k=int(top_k),
        leaving_frag=pinned_frag,
        atom_idx=pinned_idx,
        device=_default_device(),
        seed=seed,
    )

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
    """Build the Gradio Blocks application (browser UI + Remote MCP server)."""
    with gr.Blocks(title="DeepBioisostere") as demo:
        gr.Markdown(
            "# DeepBioisostere\n"
            "Autonomous bioisosteric replacement for multi-property optimization in drug design "
            "(*Nature Communications*, 2026). "
            "Available interactively below and as a Remote MCP server for AI agents."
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
                            placeholder="[*]c1ccccn1",
                        )
                        atom_idx_in = gr.Textbox(
                            label="Anchor atom index", placeholder="12"
                        )
                        seed_in = gr.Textbox(label="Random seed", placeholder="42")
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


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(mcp_server=True)
