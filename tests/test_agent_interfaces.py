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

    def test_name_resolution_is_opt_in_and_local_by_default(self, monkeypatch):
        import deepbioisostere.inspect as inspect_mod

        called: list[str] = []

        def _fake_lookup(query: str):
            called.append(query)
            if query.lower() == "fake_drug":
                return SAMPLE_SMILES, "PubChem (fake_drug)"
            return None

        monkeypatch.setattr(inspect_mod, "_lookup_external_name", _fake_lookup)
        monkeypatch.delenv("DEEPBIOISOSTERE_OFFLINE", raising=False)

        # Valid SMILES never hits external lookup.
        smi, src = inspect_mod.resolve_molecule_input(SAMPLE_SMILES)
        assert smi == SAMPLE_SMILES
        assert src is None
        assert called == []

        # Default (allow_name_lookup=False) rejects non-SMILES locally with zero outbound lookup.
        with pytest.raises(ValueError, match="Invalid SMILES"):
            inspect_molecule("fake_drug")
        assert called == []

        # Explicit opt-in resolves public drug names cleanly.
        info = inspect_molecule("fake_drug", allow_name_lookup=True)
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

        # In default local-only mode, NO malformed SMILES (including aliphatic/spaced typos) leaves locally.
        for typo_smiles in (
            "C1CCCCC",
            "CC(C",
            "CC(C)CC(N",
            "[13C]1CCCCC",
            "CC1CCCCC.[Na]",
            "Cc1ccc2cnc(N(C)CCc3ccccn3) nc2c1",
            "CC(=O)Oc1ccccc1 C(=O)O",  # stray space must not silently truncate SMILES
            "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c",
            "CC(=O)Oc1ccccc1C(=O",
            "[*]c1ccccn",
            "C[C@H](O",
            "CN(C)C#",
        ):
            with pytest.raises(ValueError, match="Invalid SMILES"):
                inspect_mod.resolve_molecule_input(typo_smiles)
        assert called == [], f"Malformed SMILES leaked to external lookup: {called}"

        # Even with opt-in allow_name_lookup=True, obvious SMILES tokens and labeled SMILES rows stay local.
        for token_smiles in (
            "Cc1ccc2cnc(N(C)CCc3ccccn3)nc2c",
            "CC(=O)Oc1ccccc1C(=O",
            "[*]c1ccccn",
            "C[C@H](O",
            "CN(C)C#",
            "CCO INTERNAL-0003",
            f"{SAMPLE_SMILES} INTERNAL-0001",
        ):
            with pytest.raises(ValueError, match="Invalid SMILES"):
                inspect_mod.resolve_molecule_input(token_smiles, allow_name_lookup=True)
        assert called == []

        # Embedded control characters and oversized queries are rejected locally.
        for bad_ctrl in ("aspirin\x00", "aspirin\ninjection"):
            with pytest.raises(ValueError, match="control characters"):
                inspect_mod.resolve_molecule_input(bad_ctrl)
        with pytest.raises(ValueError, match="too long"):
            inspect_mod.resolve_molecule_input("a" * 2001)
        assert called == []

        # Non-HTTPS URLs, disallowed hosts, and redirects are rejected.
        with pytest.raises(ValueError, match="https://"):
            inspect_mod._fetch_json("http://example.com/test.json")
        with pytest.raises(ValueError, match="Disallowed lookup host"):
            inspect_mod._fetch_json("https://example.com/test.json")
        assert (
            inspect_mod._NoRedirectHandler().redirect_request(
                None, None, 302, "Found", {}, "http://127.0.0.1/"
            )
            is None
        )

    def test_heavy_atom_cap_pinnable_flag_and_upfront_pin_validation(self):
        from deepbioisostere.inspect import MAX_HEAVY_ATOMS, validate_leaving_fragment

        # Huge alkane exceeds MAX_HEAVY_ATOMS and is rejected upfront.
        with pytest.raises(ValueError, match="heavy atoms"):
            inspect_molecule("C" * (MAX_HEAVY_ATOMS + 5))

        info = inspect_molecule(SAMPLE_SMILES)
        assert all(isinstance(f["pinnable"], bool) for f in info["fragments"])
        pinnable = [f for f in info["fragments"] if f["pinnable"]]
        assert pinnable

        # Valid pin passes; bad anchor, stray whitespace, or bad SMILES fails cleanly before model load.
        validate_leaving_fragment(
            SAMPLE_SMILES, pinnable[0]["fragment_smiles"], pinnable[0]["anchor_atom_idx"]
        )
        with pytest.raises(ValueError, match="does not match"):
            validate_leaving_fragment(SAMPLE_SMILES, "[*]c1ccccn1", 0)
        with pytest.raises(ValueError, match="Invalid leaving_frag"):
            validate_leaving_fragment(SAMPLE_SMILES, "[*]c1ccccn1 stray", 12)
        with pytest.raises(ValueError, match="Invalid leaving_frag"):
            validate_leaving_fragment(SAMPLE_SMILES, "not_a_smiles###", 0)

        # Dummy wildcard atoms ('*') are rejected cleanly instead of crashing generation.
        with pytest.raises(ValueError, match="dummy/wildcard"):
            inspect_molecule("*c1ccc(OCCN2CCOCC2)cc1")

        # Multi-component salt SMILES reports a clear multi-component reason.
        salt_info = inspect_molecule("CCOC(=O)C.[Na+]")
        assert salt_info["can_modify"] is False
        assert "Multi-component" in salt_info["reason"]

        # Size-pruned BRICS subgraph enumeration handles highly branched molecules fast.
        branched = (
            "COc1cc(OC)c(C(=O)Nc2cc(OC)c(C(=O)Nc3cc(OC)c(C(=O)"
            "Nc4cc(OC)c(OC)c(OC)c4)c(OC)c3)c(OC)c2)c(OC)c1"
        )
        branched_info = inspect_molecule(branched)
        assert branched_info["can_modify"] is True
        assert branched_info["num_replaceable_fragments"] > 0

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

    def test_inspect_json_unmodifiable_emits_pure_json(self):
        res = self.runner.invoke(app, ["inspect", "-s", "c1ccccc1", "--json"])
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload["can_modify"] is False

    def test_generate_rejects_bad_leaving_frag_upfront(self):
        res = self.runner.invoke(
            app,
            [
                "generate",
                "-s",
                SAMPLE_SMILES,
                "-t",
                "logp=-1",
                "--leaving-frag",
                "[*]c1ccccn1",
                "--atom-idx",
                "0",
            ],
        )
        assert res.exit_code == 1
        assert "does not match" in res.output

    def test_mcp_invalid_transport_exits_cleanly(self):
        pytest.importorskip("mcp")
        res = self.runner.invoke(app, ["mcp", "--transport", "bogus"])
        assert res.exit_code == 1
        assert "Unsupported transport" in res.output

    def test_read_smiles_file_supports_smi_with_ids_and_finite_target_check(self, tmp_path):
        from deepbioisostere.cli import _read_smiles_file

        smi_file = tmp_path / "compounds.smi"
        smi_file.write_text(f"# header\n{SAMPLE_SMILES} cpd-1\nCC(=O)O,cpd-2\n")
        assert _read_smiles_file(smi_file) == [SAMPLE_SMILES, "CC(=O)O"]

        names_file = tmp_path / "names.txt"
        names_file.write_text(
            "mefenamic acid\nsodium valproate,salt\nCCOC(=O)C sample-7\n"
        )
        assert _read_smiles_file(names_file, resolve_name=True) == [
            "mefenamic acid",
            "sodium valproate",
            "CCOC(=O)C",
        ]
        assert _read_smiles_file(smi_file, resolve_name=True) == [
            SAMPLE_SMILES,
            "CC(=O)O",
        ]

        res_nan = self.runner.invoke(
            app, ["generate", "-s", SAMPLE_SMILES, "-t", "mw=nan"]
        )
        assert res_nan.exit_code == 1
        assert "finite" in res_nan.output

        res_zero = self.runner.invoke(
            app, ["generate", "-s", SAMPLE_SMILES, "-t", "mw=0", "-n", "0"]
        )
        assert res_zero.exit_code == 1
        assert "--num-samples" in res_zero.output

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
        pytest.importorskip("mcp")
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

    def test_mcp_security_guards_and_bounds(self, tmp_path, monkeypatch):
        pytest.importorskip("mcp")
        mcp_mod = pytest.importorskip("deepbioisostere.mcp_server")

        # HTTP mode omits host filesystem paths from list_supported_objectives.
        http_objectives = mcp_mod.list_supported_objectives_impl(
            expose_local_paths=False
        )
        assert "cache_directory" not in http_objectives
        assert "cache_directory" in mcp_mod.list_supported_objectives_impl(
            expose_local_paths=True
        )

        # allow_file_output=False blocks output_csv even if DEEPBIOISOSTERE_MCP_OUTPUT_DIR is set.
        sandbox = tmp_path / "out"
        sandbox.mkdir()
        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_OUTPUT_DIR", str(sandbox))
        with pytest.raises(ValueError, match="disabled in HTTP mode"):
            mcp_mod._resolve_output_csv(
                "results.csv", allow_file_output=False, output_dir=sandbox
            )
        assert (
            mcp_mod._resolve_output_csv(
                None, allow_file_output=False, output_dir=None
            )
            is None
        )

        # Non-.csv files and directories are rejected in ALL modes (including stdio).
        with pytest.raises(ValueError, match=r"\.csv"):
            mcp_mod._resolve_output_csv(
                str(tmp_path / ".bashrc"), allow_file_output=True, output_dir=None
            )
        dir_csv = tmp_path / "dir.csv"
        dir_csv.mkdir()
        with pytest.raises(ValueError, match="directory"):
            mcp_mod._resolve_output_csv(
                str(dir_csv), allow_file_output=True, output_dir=None
            )

        # Sandbox output_dir rejects path traversal, NUL bytes, non-.csv, symlinks, file ancestors, and overwrites.
        with pytest.raises(ValueError, match="NUL"):
            mcp_mod._resolve_output_csv(
                "bad\x00name.csv", allow_file_output=True, output_dir=sandbox
            )

        # Missing sandbox root is created automatically on write instead of failing post-inference.
        fresh_sandbox = tmp_path / "new_sandbox"
        fresh_csv = mcp_mod._resolve_output_csv(
            "sub/results.csv", allow_file_output=True, output_dir=fresh_sandbox
        )
        assert fresh_csv is not None
        mcp_mod._write_csv_safely(
            pd.DataFrame({"a": [1]}), fresh_csv, sandbox_root=fresh_sandbox
        )
        assert fresh_csv.is_file()

        # Failed CSV write inside sandbox cleans up the partial file and returns a sanitized ValueError.
        class _BrokenDF:
            def to_csv(self, *_args, **_kwargs):
                raise OSError(28, "No space left on device")

        enospc_path = fresh_sandbox / "enospc.csv"
        with pytest.raises(ValueError, match="Unable to write output_csv"):
            mcp_mod._write_csv_safely(
                _BrokenDF(), enospc_path, sandbox_root=fresh_sandbox
            )
        assert not enospc_path.exists()

        ok_path = mcp_mod._resolve_output_csv(
            "run1/results.csv", allow_file_output=True, output_dir=sandbox
        )
        assert ok_path == (sandbox / "run1" / "results.csv")
        mcp_mod._write_csv_safely(pd.DataFrame({"a": [1]}), ok_path, sandbox_root=sandbox)
        assert ok_path.is_file()
        with pytest.raises(ValueError, match="already exists"):
            mcp_mod._write_csv_safely(
                pd.DataFrame({"a": [2]}), ok_path, sandbox_root=sandbox
            )

        existing = sandbox / "taken.csv"
        existing.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError, match="already exists"):
            mcp_mod._resolve_output_csv(
                "taken.csv", allow_file_output=True, output_dir=sandbox
            )
        with pytest.raises(ValueError, match="non-directory"):
            mcp_mod._resolve_output_csv(
                "taken.csv/sub.csv", allow_file_output=True, output_dir=sandbox
            )
        symlink_csv = tmp_path / "alias.csv"
        symlink_csv.symlink_to(existing)
        with pytest.raises(ValueError, match="symbolic link"):
            mcp_mod._resolve_output_csv(
                str(symlink_csv), allow_file_output=True, output_dir=None
            )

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

        # Numeric, seed, batch-size, total-work, device, and fragment-type bounds.
        with pytest.raises(ValueError, match="finite"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": float("nan")}
            )
        with pytest.raises(ValueError, match="seed must be between"):
            mcp_mod.suggest_bioisosteres_impl(
                SAMPLE_SMILES, targets={"logp": -1.0}, seed=-1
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
        with pytest.raises(ValueError, match="Total batch work"):
            mcp_mod.batch_optimize_impl(
                [SAMPLE_SMILES] * 50,
                targets={"logp": -1.0},
                num_samples=100,
            )

        # Transport security handles explicit allowlists, comma-only values, and origin-only configs.
        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS", " , ")
        monkeypatch.delenv("DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS", raising=False)
        assert mcp_mod.build_transport_security("127.0.0.1") is None

        monkeypatch.delenv("DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS", raising=False)
        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS", "http://127.0.0.1:8765")
        ts_loopback = mcp_mod.build_transport_security("127.0.0.1")
        assert ts_loopback is not None
        assert "127.0.0.1:*" in ts_loopback.allowed_hosts
        with pytest.raises(ValueError, match="DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS"):
            mcp_mod.build_transport_security("0.0.0.0")

        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_ALLOWED_HOSTS", "demo.example.com")
        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_ALLOWED_ORIGINS", "https://demo.example.com")
        ts = mcp_mod.build_transport_security("0.0.0.0")
        assert ts is not None
        assert ts.enable_dns_rebinding_protection is True
        assert ts.allowed_hosts == ["demo.example.com"]
        assert ts.allowed_origins == ["https://demo.example.com"]

        # list_supported_objectives_impl must not block while _INFERENCE_LOCK is held.
        with mcp_mod._INFERENCE_LOCK:
            objs = mcp_mod.list_supported_objectives_impl(expose_local_paths=False)
            assert len(objs["supported_combinations"]) == 7

        # Non-default HF revision does not silently reuse the default warm cache offline.
        from deepbioisostere.assets import AssetError, resolve_checkpoint

        default_ckpt = tmp_path / "cache" / "checkpoints" / "DeepBioisostere_mw.pt"
        default_ckpt.parent.mkdir(parents=True)
        default_ckpt.write_bytes(b"default")
        monkeypatch.delenv("DEEPBIOISOSTERE_ASSET_DIR", raising=False)
        monkeypatch.setenv("DEEPBIOISOSTERE_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("DEEPBIOISOSTERE_OFFLINE", "1")
        monkeypatch.setenv("DEEPBIOISOSTERE_HF_REVISION", "deadbeef" * 5)
        with pytest.raises(AssetError, match="Offline mode"):
            resolve_checkpoint(["mw"])

        # Generator.merge_fragment handles empty merge_plans without IndexError.
        from deepbioisostere.generate import GEN_COLUMNS, Generator

        dummy_gen = object.__new__(Generator)
        empty_df = dummy_gen.merge_fragment([], [], 0)
        assert list(empty_df.columns) == GEN_COLUMNS
        assert empty_df.empty

    def test_mcp_stdio_roundtrip(self):
        """Spawn the real deepbioisostere-mcp subprocess and verify tools + ToolError feedback."""
        import asyncio
        import sys

        mcp_client = pytest.importorskip("mcp")
        from mcp.client.stdio import stdio_client

        async def _run():
            import os

            params = mcp_client.StdioServerParameters(
                command=sys.executable,
                args=["-m", "deepbioisostere.mcp_server"],
            )
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                async with stdio_client(params, errlog=devnull) as (
                    read_stream,
                    write_stream,
                ):
                    async with mcp_client.ClientSession(
                        read_stream, write_stream
                    ) as session:
                        await session.initialize()
                        tools_res = await session.list_tools()
                        names = sorted(t.name for t in tools_res.tools)
                        assert names == [
                            "batch_optimize",
                            "inspect_molecule",
                            "list_supported_objectives",
                            "suggest_bioisosteres",
                        ]

                        obj_res = await session.call_tool(
                            "list_supported_objectives", {}
                        )
                        obj_data = json.loads(obj_res.content[0].text)
                        assert len(obj_data["supported_combinations"]) == 7

                        insp_res = await session.call_tool(
                            "inspect_molecule", {"smiles": SAMPLE_SMILES}
                        )
                        insp_data = json.loads(insp_res.content[0].text)
                        assert insp_data["can_modify"] is True
                        assert insp_data["num_replaceable_fragments"] > 0

                        # Verify ToolError preserves actionable validation details over MCP 2.x.
                        err_res = await session.call_tool(
                            "suggest_bioisosteres",
                            {
                                "smiles": SAMPLE_SMILES,
                                "targets": {"logp": -1.0, "qed": 0.1},
                            },
                        )
                        assert err_res.is_error is True
                        assert "No published checkpoint" in err_res.content[0].text

        asyncio.run(_run())


class TestGradioApp:
    def test_optional_none_inputs_and_mcp_http_route(self, monkeypatch):
        """Verify Gradio UI handling, input-order highlighting, and slashless POST /mcp."""
        gr = pytest.importorskip("gradio")
        import sys
        from pathlib import Path

        from starlette.testclient import TestClient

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
                    "canonical_smiles": SAMPLE_SMILES,
                    "properties": {"logp": 3.0, "mw": 278.0, "qed": 0.7, "sa": 2.3},
                },
                "targets": kwargs["targets"],
                "mode": "autonomous",
                "num_generated": 1,
                "candidates": [
                    {
                        "input_smiles": kwargs["smiles"],
                        "smiles": SAMPLE_SMILES,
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
        assert captured["resolve_name"] is False

        # Malformed Gradio inputs and AssetError raise gr.Error instead of 500s.
        with pytest.raises(gr.Error):
            gradio_app.run_bioisosteric_replacement(
                SAMPLE_SMILES, "+", -1.0, 0.0, 20, 9
            )
        with pytest.raises(gr.Error):
            gradio_app.run_bioisosteric_replacement(
                SAMPLE_SMILES, "logp + mw", -1.0, 0.0, None, 9
            )
        with pytest.raises(gr.Error):
            gradio_app.run_bioisosteric_replacement(
                SAMPLE_SMILES, "logp + mw", "bad_num", 0.0, 20, 9
            )
        from deepbioisostere.assets import AssetError

        def _raise_asset(**_kwargs):
            raise AssetError("offline missing checkpoint")

        monkeypatch.setattr(gradio_app, "suggest_bioisosteres_impl", _raise_asset)
        with pytest.raises(gr.Error, match="offline missing checkpoint"):
            gradio_app.run_bioisosteric_replacement(
                SAMPLE_SMILES, "logp + mw", -1.0, 0.0, 20, 9
            )

        # Verify changed-fragment highlighting locates unique matches and suppresses ambiguous unanchored matches.
        from rdkit import Chem

        mol = Chem.MolFromSmiles(SAMPLE_SMILES)
        atoms, bonds = gradio_app._match_fragment_atoms_and_bonds(mol, "[14*]c1ccccn1")
        assert len(atoms) == 6
        assert len(bonds) == 6

        ambig_mol = Chem.MolFromSmiles("CCOc1ccc(OCC)cc1C")
        ambig_atoms, ambig_bonds = gradio_app._match_fragment_atoms_and_bonds(
            ambig_mol, "[*]OCC"
        )
        assert ambig_atoms == []
        assert ambig_bonds == []

        # Verify POST /mcp (slashless), POST /mcp/, DNS rebinding, and Bearer auth.
        monkeypatch.setenv("DEEPBIOISOSTERE_MCP_API_KEY", "test-secret-token")
        fastapi_app = gradio_app.build_app(host="127.0.0.1")
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        }
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        with TestClient(fastapi_app, base_url="http://127.0.0.1:7860") as client:
            # Missing bearer token -> 401
            unauth = client.post("/mcp", json=init_payload, headers=headers)
            assert unauth.status_code == 401

            # Valid bearer token -> 200 on both /mcp and /mcp/
            auth_headers = {**headers, "Authorization": "Bearer test-secret-token"}
            ok = client.post("/mcp", json=init_payload, headers=auth_headers)
            assert ok.status_code == 200, ok.text
            ok_slash = client.post("/mcp/", json=init_payload, headers=auth_headers)
            assert ok_slash.status_code == 200, ok_slash.text

            # Forged Host header -> 421 DNS rebinding protection
            bad_host = client.post(
                "/mcp",
                json=init_payload,
                headers={**auth_headers, "Host": "evil.example.com:7860"},
            )
            assert bad_host.status_code == 421

            # Gradio root UI still serves 200
            ui = client.get("/")
            assert ui.status_code == 200
