---
name: deepbioisostere
description: Perform autonomous or site-pinned bioisosteric replacement for multi-property lead optimization using DeepBioisostere (MCP server or CLI). Use when asked to suggest bioisosteres, adjust logP, MW, QED, or synthetic accessibility (SAscore) of a drug candidate while preserving activity, or refine structure-based hit compounds.
---

# DeepBioisostere Agent Skill

Use DeepBioisostere to propose bioisosteric analogs that shift one or more molecular properties toward user-specified deltas (`logp`, `mw`, `qed`, `sa`) while preserving target activity patterns learned from ChEMBL bioassay matched molecular pairs.

## Prefer MCP over repeated CLI calls

Every standalone CLI invocation loads the ~713 MB fragment library cache (~7 GB RAM) and embeds 140,096 fragments (~20–30 s on CPU). Prefer the warm MCP server (`deepbioisostere-mcp`) whenever iterating across multiple compounds or property targets. For proprietary or unpublished series, run the local MCP server with a local/zero-retention LLM (or the offline CLI) and set `DEEPBIOISOSTERE_OFFLINE=1` to block all PubChem/ChEMBL name lookups.

**Session cold-start heads-up:** In local `stdio` mode, restarting the host client (Antigravity, Codex, Claude Desktop, Claude Code, Cursor) starts a fresh MCP subprocess, so the very first `suggest_bioisosteres` or `batch_optimize` call for an objective combination not yet listed in `list_supported_objectives().warm_generators_loaded` takes ~20–30 s on CPU (plus a one-time Hugging Face download if not yet cached). Briefly tell the user this before invoking a cold generation call, and note that follow-up calls in the same session reuse the warm cache (~0.1 s for site-pinned queries, ~5–10 s for autonomous full-library scoring on CPU). To keep the cache warm across client restarts, run a persistent HTTP server (`deepbioisostere-mcp --transport streamable-http --port 8765`).

## Supported property combinations (7 published checkpoints)

Only these 7 property sets have trained checkpoints:
- Single property: `logp`, `mw`, `qed`, `sa`
- Paired multi-property: `logp` + `mw`, `mw` + `qed`, `qed` + `sa`

Do not request untrained pairs (`logp+qed`, `logp+sa`, `mw+sa`). When you need to change one property while holding molecular size or drug-likeness steady, pick the matching pair (for example, `{"mw": 0, "logp": -1}` or `{"qed": 0.1, "sa": -1.0}`).

## Recommended medicinal chemistry workflow

1. **Inspect the starting compound first** (`inspect_molecule` or `deepbioisostere inspect -s "<SMILES>" --json`).
   - Confirm the SMILES is valid and `can_modify` is `true` (has at least one replaceable BRICS fragment within the 12-heavy-atom and half-molecule limits).
   - Check baseline `logp`, `mw`, `qed`, and `sa` so target deltas make chemical sense (lower `sa` is easier to synthesize; higher `qed` is more drug-like).
2. **Choose autonomous vs. site-pinned replacement**:
   - **Autonomous mode** (default): omit `leaving_frag` and `atom_idx` when you want the model to decide which substructure best achieves the target shift (for example, removing a polar group to raise `logp` or a hydrophobic group to lower `logp`).
   - **Site-pinned mode**: pass `leaving_frag` (`fragment_smiles`) and `atom_idx` (`anchor_atom_idx`) copied verbatim from `inspect_molecule` (select only entries with `pinnable: true`) when a pharmacophore must stay fixed or a specific subpocket moiety is targeted (such as overcoming a resistance mutation in a defined subpocket).
3. **Generate and rank analogs**:
   - Via MCP: call `suggest_bioisosteres(smiles, targets, num_samples=20, top_k=10)` for interactive exploration (pass `resolve_name=true` only when resolving a public drug name or ChEMBL ID), or `batch_optimize(...)` for libraries (pass an optional `.csv` path in local stdio mode to save full results; omit `output_csv` in HTTP mode to receive compact JSON summaries).
   - Via CLI:
     ```bash
     deepbioisostere generate \
       --smiles "<SMILES>" \
       --target mw=0 --target logp=-1 \
       --num-samples 20 --top-k 10 --json
     ```
   - For site-pinned CLI generation, add `--leaving-frag "<fragment_smiles>" --atom-idx <anchor_atom_idx>`.
4. **Report results clearly to the chemist**:
   - Report the replaced fragment (`leaving_fragment` -> `inserting_fragment`), proposed SMILES, new property values, and exact deltas (`deltas.logp`, `deltas.mw`, `deltas.qed`, `deltas.sa`) alongside baseline properties.
   - If the user has a target protein structure, follow up by docking or scoring the top proposed analogs to verify pocket fit before synthesis.
