"""Tests for agent-facing interfaces: molecule inspection, CLI JSON, and MCP server."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from deepbioisostere.cli import app
from deepbioisostere.dataset import InferenceDataset
from deepbioisostere.inspect import (
    enrich_with_deltas,
    format_generation_records,
    inspect_molecule,
)

SAMPLE_SMILES = "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c1"


class TestInspectMolecule:
    def test_valid_molecule_lists_fragments_compatible_with_inference_dataset(self):
        info = inspect_molecule(SAMPLE_SMILES)
        assert info["can_modify"] is True
        assert info["num_replaceable_fragments"] == len(info["fragments"])
        assert info["num_replaceable_fragments"] > 0
        for key in ("logp", "mw", "qed", "sa"):
            assert isinstance(info["properties"][key], float)

        # Every pinnable fragment (anchor_atom_idx != None) must be accepted by
        # InferenceDataset.set_leaving_frag (exact path used by generate_with_leaving_frag).
        pinnable = [f for f in info["fragments"] if f["anchor_atom_idx"] is not None]
        assert len(pinnable) > 0
        for frag in pinnable:
            ds = InferenceDataset(
                smiles_list=[SAMPLE_SMILES], conditioner=None, prop_dict_list=None
            )
            ds.set_leaving_frag_inform(
                [frag["fragment_smiles"]], [frag["anchor_atom_idx"]]
            )
            item = ds[0]
            assert item is not None, f"Rejected fragment: {frag}"
            assert item["data"].num_allowed_subgraph == 1

    def test_invalid_smiles_raises_value_error(self, monkeypatch):
        monkeypatch.setenv("DEEPBIOISOSTERE_OFFLINE", "1")
        with pytest.raises(ValueError, match="Invalid SMILES"):
            inspect_molecule("not_a_valid_smiles")

    def test_name_resolution_uses_external_lookup_only_for_non_smiles(self, monkeypatch):
        import deepbioisostere.inspect as inspect_mod

        called: list[str] = []

        def _fake_lookup(query: str):
            called.append(query)
            if query.lower() == "fake_drug":
                return SAMPLE_SMILES, "PubChem (fake_drug)"
            return None

        monkeypatch.setattr(inspect_mod, "_lookup_external_name", _fake_lookup)
        monkeypatch.delenv("DEEPBIOISOSTERE_OFFLINE", raising=False)

        # Valid SMILES must never hit external lookup.
        smi, src = inspect_mod.resolve_molecule_input(SAMPLE_SMILES)
        assert smi == SAMPLE_SMILES
        assert src is None
        assert called == []

        # Non-SMILES drug name resolves cleanly.
        info = inspect_molecule("fake_drug")
        assert called == ["fake_drug"]
        assert info["resolved_from"] == "PubChem (fake_drug)"
        assert info["canonical_smiles"] == SAMPLE_SMILES
        assert info["can_modify"] is True

    def test_malformed_smiles_never_leaks_to_external_lookup(self, monkeypatch):
        import deepbioisostere.inspect as inspect_mod

        called: list[str] = []

        def _fake_lookup(query: str):
            called.append(query)

        monkeypatch.setattr(inspect_mod, "_lookup_external_name", _fake_lookup)
        monkeypatch.delenv("DEEPBIOISOSTERE_OFFLINE", raising=False)

        for typo_smiles in (
            "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c",  # unclosed ring
            "CC(=O)Oc1ccccc1C(=O",  # broken carbonyl
            "[*]c1ccccn",  # broken fragment
            "C[C@H](O",  # broken stereocenter
            "CN(C)C#",  # dangling triple bond
        ):
            with pytest.raises(ValueError, match="Invalid SMILES"):
                inspect_mod.resolve_molecule_input(typo_smiles)
        assert called == [], f"Malformed SMILES leaked to external lookup: {called}"

        # Embedded control characters and oversized queries are rejected locally.
        for bad_ctrl in ("aspirin\x00", "aspirin\ninjection"):
            with pytest.raises(ValueError, match="control characters"):
                inspect_mod.resolve_molecule_input(bad_ctrl)
        with pytest.raises(ValueError, match="too long"):
            inspect_mod.resolve_molecule_input("a" * 2001)
        assert called == []

        # Non-HTTPS URLs are rejected inside _fetch_json.
        with pytest.raises(ValueError, match="https://"):
            inspect_mod._fetch_json("http://example.com/test.json")

    def test_no_brics_bond_reports_not_modifiable(self):
        info = inspect_molecule("c1ccccc1")  # benzene has no BRICS bonds
        assert info["can_modify"] is False
        assert info["fragments"] == []
        assert "BRICS" in info["reason"]


class TestDeltaEnrichment:
    def test_enrich_and_format_generation_records(self):
        raw = pd.DataFrame(
            [
                {
                    "INPUT-MOL-IDX": 0,
                    "INPUT-MOL-SMI": SAMPLE_SMILES,
                    "GEN-MOL-SMI": "Cc1ccc2cnc(N(C)CCc3cccnc3)nc2c1",
                    "LEAVING-FRAG-SMI": "[14*]c1ccccn1",
                    "INSERTING-FRAG-SMI": "[14*]c1cccnc1",
                    "PREDICTED-PROB": 0.42,
                    "LOGP": 2.5,
                    "MW": 266.15,
                    "QED": 0.85,
                    "SA": 2.1,
                }
            ]
        )
        enriched = enrich_with_deltas(raw)
        assert "DELTA-LOGP" in enriched.columns
        assert enriched["DELTA-LOGP"].iloc[0] == pytest.approx(
            2.5 - enriched["INPUT-LOGP"].iloc[0]
        )

        records = format_generation_records(raw, top_k=1)
        assert len(records) == 1
        rec = records[0]
        assert rec["smiles"] == "Cc1ccc2cnc(N(C)CCc3cccnc3)nc2c1"
        assert rec["deltas"]["logp"] == pytest.approx(
            round(enriched["DELTA-LOGP"].iloc[0], 4)
        )

    def test_enrich_empty_dataframe(self):
        empty = pd.DataFrame(
            columns=[
                "INPUT-MOL-IDX",
                "INPUT-MOL-SMI",
                "GEN-MOL-SMI",
                "LEAVING-FRAG-SMI",
                "INSERTING-FRAG-SMI",
                "PREDICTED-PROB",
                "LOGP",
                "MW",
                "QED",
                "SA",
            ]
        )
        enriched = enrich_with_deltas(empty)
        assert enriched.empty
        assert "DELTA-SA" in enriched.columns


class TestCliAgentCommands:
    def setup_method(self):
        self.runner = CliRunner()

    def test_inspect_json(self):
        res = self.runner.invoke(app, ["inspect", "-s", SAMPLE_SMILES, "--json"])
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload["can_modify"] is True
        assert payload["num_replaceable_fragments"] > 0

    def test_inspect_invalid_smiles_exits_nonzero(self):
        res = self.runner.invoke(app, ["inspect", "-s", "invalid###"])
        assert res.exit_code == 1

    def test_generate_validates_leaving_frag_pair(self):
        res = self.runner.invoke(
            app,
            [
                "generate",
                "-s",
                SAMPLE_SMILES,
                "-t",
                "mw=0",
                "--leaving-frag",
                "[*]c1ccccn1",
            ],
        )
        assert res.exit_code == 1
        assert "atom-idx" in res.output

    def test_generate_rejects_unmodifiable_smiles_before_loading_model(self):
        res = self.runner.invoke(
            app, ["generate", "-s", "c1ccccc1", "-t", "logp=-1", "--json"]
        )
        assert res.exit_code == 1
        assert "Cannot modify" in res.output


class TestMcpServer:
    def test_mcp_validation_and_tool_registration(self):
        mcp_mod = pytest.importorskip("deepbioisostere.mcp_server")

        objectives = mcp_mod.list_supported_objectives_impl()
        assert len(objectives["supported_combinations"]) == 7
        assert ["logp", "mw"] in objectives["supported_combinations"]

        inspected = mcp_mod.inspect_molecule_impl(SAMPLE_SMILES)
        assert inspected["can_modify"] is True

        with pytest.raises(ValueError, match="No published checkpoint"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": -1.0, "qed": 0.1}
            )

        with pytest.raises(ValueError, match="leaving_frag and atom_idx"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES,
                targets={"logp": -1.0, "mw": 0.0},
                leaving_frag="[*]c1ccccn1",
            )

        # Verify MCPServer exposes the exact 4 expected tools.
        import asyncio

        server = mcp_mod.create_server()
        assert "warm_generators_loaded" in (server.instructions or "")
        assert "20-30 seconds" in (server.instructions or "")
        tools = asyncio.run(server.list_tools())
        tool_names = sorted(t.name for t in tools)
        assert tool_names == [
            "batch_optimize",
            "inspect_molecule",
            "list_supported_objectives",
            "suggest_bioisosteres",
        ]
        by_name = {t.name: t for t in tools}
        assert "20-30s" in (by_name["suggest_bioisosteres"].description or "")
        assert "20-30s" in (by_name["batch_optimize"].description or "")

    def test_mcp_security_guards_and_bounds(self, tmp_path):
        mcp_mod = pytest.importorskip("deepbioisostere.mcp_server")

        # HTTP mode omits host filesystem paths from list_supported_objectives.
        http_objectives = mcp_mod.list_supported_objectives_impl(
            expose_local_paths=False
        )
        assert "cache_directory" not in http_objectives
        assert "cache_directory" in mcp_mod.list_supported_objectives_impl(
            expose_local_paths=True
        )

        # HTTP mode blocks arbitrary server-side CSV writes unless output_dir is set.
        with pytest.raises(ValueError, match="disabled in HTTP mode"):
            mcp_mod._resolve_output_csv(
                "/tmp/evil.csv", allow_file_output=False, output_dir=None
            )
        assert (
            mcp_mod._resolve_output_csv(
                None, allow_file_output=False, output_dir=None
            )
            is None
        )

        # Sandbox output_dir rejects path traversal and non-.csv extensions.
        sandbox = tmp_path / "out"
        sandbox.mkdir()
        ok_path = mcp_mod._resolve_output_csv(
            "run1/results.csv", allow_file_output=True, output_dir=sandbox
        )
        assert ok_path == (sandbox / "run1" / "results.csv").resolve()

        with pytest.raises(ValueError, match="configured output directory"):
            mcp_mod._resolve_output_csv(
                "../escape.csv", allow_file_output=True, output_dir=sandbox
            )
        with pytest.raises(ValueError, match="configured output directory"):
            mcp_mod._resolve_output_csv(
                str(tmp_path / "outside.csv"),
                allow_file_output=True,
                output_dir=sandbox,
            )
        with pytest.raises(ValueError, match=r"\.csv"):
            mcp_mod._resolve_output_csv(
                "script.py", allow_file_output=True, output_dir=sandbox
            )

        # Numeric, batch-size, device, and fragment-type bounds.
        with pytest.raises(ValueError, match="finite"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": float("nan")}
            )
        with pytest.raises(ValueError, match="between 1 and"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES,
                targets={"logp": -1.0},
                num_samples=mcp_mod.MAX_NUM_SAMPLES + 1,
            )
        with pytest.raises(ValueError, match="between 1 and"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES,
                targets={"logp": -1.0},
                top_k=mcp_mod.MAX_TOP_K + 1,
            )
        with pytest.raises(ValueError, match="Unsupported device"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": -1.0}, device="cuda:0;rm -rf /"
            )
        with pytest.raises(ValueError, match="Unsupported new_frag_type"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": -1.0}, new_frag_type="evil"
            )
        with pytest.raises(ValueError, match="at most"):
            mcp_mod.batch_optimize_impl(
                [SAMPLE_SMILES] * (mcp_mod.MAX_BATCH_SIZE + 1),
                targets={"logp": -1.0},
            )

    def test_mcp_stdio_roundtrip(self):
        """Spawn the real deepbioisostere-mcp subprocess and call tools over stdio JSON-RPC."""
        import asyncio
        import sys

        mcp_client = pytest.importorskip("mcp")
        from mcp.client.stdio import stdio_client

        async def _run():
            params = mcp_client.StdioServerParameters(
                command=sys.executable,
                args=["-m", "deepbioisostere.mcp_server"],
            )
            async with stdio_client(params) as (read_stream, write_stream):
                async with mcp_client.ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    names = sorted(t.name for t in tools_res.tools)
                    assert names == [
                        "batch_optimize",
                        "inspect_molecule",
                        "list_supported_objectives",
                        "suggest_bioisosteres",
                    ]

                    obj_res = await session.call_tool("list_supported_objectives", {})
                    obj_data = json.loads(obj_res.content[0].text)
                    assert len(obj_data["supported_combinations"]) == 7

                    insp_res = await session.call_tool(
                        "inspect_molecule", {"smiles": SAMPLE_SMILES}
                    )
                    insp_data = json.loads(insp_res.content[0].text)
                    assert insp_data["can_modify"] is True
                    assert insp_data["num_replaceable_fragments"] > 0

        asyncio.run(_run())


class TestGradioApp:
    def test_optional_none_inputs_do_not_crash_with_attribute_error(self, monkeypatch):
        """Regression test: Gradio 6 sends None for untouched empty Textboxes."""
        pytest.importorskip("gradio")
        import sys
        from pathlib import Path

        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        import app as gradio_app

        captured: dict = {}

        def _fake_suggest(**kwargs):
            captured.update(kwargs)
            return {
                "input": {
                    "smiles": kwargs["smiles"],
                    "canonical_smiles": kwargs["smiles"],
                    "properties": {"logp": 3.0, "mw": 278.0, "qed": 0.7, "sa": 2.3},
                },
                "targets": kwargs["targets"],
                "mode": "autonomous",
                "num_generated": 1,
                "candidates": [
                    {
                        "input_smiles": kwargs["smiles"],
                        "smiles": kwargs["smiles"],
                        "leaving_fragment": "[14*]c1ccccn1",
                        "inserting_fragment": "[14*]c1cccnc1",
                        "probability": 0.5,
                        "properties": {"logp": 2.1, "mw": 278.0, "qed": 0.8, "sa": 2.2},
                        "deltas": {"logp": -0.9, "mw": 0.0, "qed": 0.1, "sa": -0.1},
                    }
                ],
            }

        monkeypatch.setattr(gradio_app, "suggest_bioisosteres_impl", _fake_suggest)
        input_img, summary_md, grid, df, raw_json = gradio_app.run_bioisosteric_replacement(
            SAMPLE_SMILES, "logp + mw", -1.0, 0.0, 20, 9, None, None, None
        )
        assert input_img is not None
        assert SAMPLE_SMILES in summary_md
        assert grid is not None
        assert len(df) == 1
        assert json.loads(raw_json)["num_generated"] == 1
        assert captured["leaving_frag"] is None
        assert captured["atom_idx"] is None
        assert captured["seed"] is None

        # Verify changed-fragment highlighting locates real atoms/bonds on the analog.
        from rdkit import Chem

        mol = Chem.MolFromSmiles(SAMPLE_SMILES)
        atoms, bonds = gradio_app._match_fragment_atoms_and_bonds(mol, "[14*]c1ccccn1")
        assert len(atoms) == 6
        assert len(bonds) == 6

        fastapi_app = gradio_app.build_app()
        assert fastapi_app is not None
