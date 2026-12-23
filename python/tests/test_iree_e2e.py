"""End-to-end production compilation & inference tests on IREE (`llm` -> IREE `.vmfb` -> Runtime).

Verifies:
  1. Cache-free 2-layer GQA Transformer exported to nested `llm` + `torch` MLIR,
     saved with a real `.safetensors` shard, lowered to IREE Input MLIR, compiled to
     `llvm-cpu` `.vmfb`, and executed via generic `IREELLMRuntime`.
  2. Exact prefill & multi-step autoregressive decode agreement against PyTorch!
  3. Multi-backend AOT cross-compilation of the exact same IR to `cuda` (`sm_80`)
     and `rocm` (`gfx942`).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mlir_llm.backends.iree import (
    IREELoweringOptions,
    compile_iree_mlir_to_vmfb,
    lower_and_compile_to_iree,
)
from mlir_llm.config import LLMExportConfig
from mlir_llm.exporter import LLMExporter
from mlir_llm.runtime import IREELLMRuntime


class _MiniGQADecoderLayer(nn.Module):
    def __init__(self, hidden: int = 64, q_heads: int = 4, kv_heads: int = 2) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // q_heads
        self.q_proj = nn.Linear(hidden, q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=False)
        self.fc2 = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        rep = self.q_heads // self.kv_heads
        k_exp = k.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )
        v_exp = v.unsqueeze(2).expand(bsz, self.kv_heads, rep, seq, self.head_dim).reshape(
            bsz, self.q_heads, seq, self.head_dim
        )
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        attn = attn.transpose(1, 2).reshape(bsz, seq, -1)
        h = x + self.o_proj(attn)
        return h + self.fc2(F.silu(self.fc1(h)))


class _MiniGQACausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniGQADecoderLayer(hidden), _MiniGQADecoderLayer(hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # Touch position_ids so signature matches standard (input_ids, position_ids)
        _ = position_ids
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class TestIREEEndToEnd(unittest.TestCase):
    def test_iree_safetensors_runtime_matches_pytorch_and_multibackend_compiles(self) -> None:
        torch.manual_seed(42)
        model = _MiniGQACausalLM(vocab=64, hidden=64).to(torch.float32).eval()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "weights"
            model_dir.mkdir()
            save_file(dict(model.named_parameters()), str(model_dir / "model.safetensors"))

            sample_ids = torch.tensor([[2, 5, 9, 12]], dtype=torch.long)
            sample_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
            seq_dim = torch.export.Dim("seq", min=2, max=64)

            exporter = LLMExporter(LLMExportConfig(model_name="mini_gqa_iree"))
            res = exporter.export_pytorch_module(
                model,
                (sample_ids, sample_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}},
                vocab_size=64,
                hidden_size=64,
                model_path=model_dir,
            )
            exp_dir = tmp_dir / "exported"
            res.save(exp_dir)

            # 1. Compile to llvm-cpu & execute via generic IREELLMRuntime
            opts_cpu = IREELoweringOptions(max_cache_len=64, target_backend="llvm-cpu")
            vmfb_cpu, iree_mlir_path = lower_and_compile_to_iree(exp_dir, options=opts_cpu)
            self.assertTrue(vmfb_cpu.exists())
            assert iree_mlir_path is not None

            rt = IREELLMRuntime(exp_dir, vmfb_cpu, device="local-task", max_cache_len=64)
            iree_prefill = rt.prefill(sample_ids.numpy())
            with torch.no_grad():
                pt_prefill = model(sample_ids, sample_pos).numpy()

            np.testing.assert_allclose(iree_prefill, pt_prefill, rtol=1e-4, atol=1e-4)

            # Verify 4 autoregressive greedy decode steps match full-prefix PyTorch step-by-step!
            iree_gen = rt.generate_greedy(sample_ids.numpy(), max_new_tokens=4)
            cur_ids = sample_ids.clone()
            pt_gen: list[int] = []
            with torch.no_grad():
                for _ in range(4):
                    pos = torch.arange(cur_ids.shape[1], dtype=torch.long).unsqueeze(0)
                    nxt = int(torch.argmax(model(cur_ids, pos)[0, -1]).item())
                    pt_gen.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            self.assertEqual(iree_gen, pt_gen)

            # 2. Multi-backend AOT cross-compilation of the exact same IREE MLIR!
            iree_mlir_text = iree_mlir_path.read_text(encoding="utf-8")
            vmfb_cuda = compile_iree_mlir_to_vmfb(
                iree_mlir_text,
                options=IREELoweringOptions(
                    max_cache_len=64, target_backend="cuda", target_chip="sm_80"
                ),
            )
            self.assertGreater(len(vmfb_cuda), 1024)

            vmfb_rocm = compile_iree_mlir_to_vmfb(
                iree_mlir_text,
                options=IREELoweringOptions(
                    max_cache_len=64, target_backend="rocm", target_chip="gfx942"
                ),
            )
            self.assertGreater(len(vmfb_rocm), 1024)

    def test_multimodal_four_stage_vlm_lowering_and_runtime(self) -> None:
        """Verifies full 4-stage VLM (image_encoder -> language_model -> lm_head -> decode).

        Checks stateless stage lowering, `llm.token_select`, zero-copy `@__embed_tokens`,
        3D mRoPE `position_ids` (`[4, 1, ?]`), multimodal embedding merge, and exact
        step-by-step greedy generation agreement with PyTorch.
        """
        import json
        from mlir_llm.passes.fx_to_llm import FXToLLMDialectConverter
        from mlir_llm.runtime.iree_runtime import _build_mrope_position_ids

        torch.manual_seed(7)
        vocab, hidden, pix_dim, img_tok = 64, 64, 16, 61

        class _MiniLMBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.layers = nn.ModuleList([_MiniGQADecoderLayer(hidden)])

            def forward(
                self,
                inputs_embeds: torch.Tensor | None = None,
                input_ids: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
            ) -> torch.Tensor:
                _ = position_ids
                h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
                for layer in self.layers:
                    h = layer(h)
                return h

        class _MiniVLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vis_proj = nn.Linear(pix_dim, hidden, bias=False)
                self.lm = _MiniLMBackbone()
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

        vlm = _MiniVLM().to(torch.float32).eval()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "vlm_weights"
            model_dir.mkdir()

            # Save safetensors with canonical keys + config.json containing image_token_id
            state_dict = {
                "model.visual.proj.weight": vlm.vis_proj.weight.detach(),
                "model.language_model.embed_tokens.weight": vlm.lm.embed_tokens.weight.detach(),
                "model.language_model.layers.0.q_proj.weight": vlm.lm.layers[0].q_proj.weight.detach(),
                "model.language_model.layers.0.k_proj.weight": vlm.lm.layers[0].k_proj.weight.detach(),
                "model.language_model.layers.0.v_proj.weight": vlm.lm.layers[0].v_proj.weight.detach(),
                "model.language_model.layers.0.o_proj.weight": vlm.lm.layers[0].o_proj.weight.detach(),
                "model.language_model.layers.0.fc1.weight": vlm.lm.layers[0].fc1.weight.detach(),
                "model.language_model.layers.0.fc2.weight": vlm.lm.layers[0].fc2.weight.detach(),
                "lm_head.weight": vlm.lm_head.weight.detach(),
            }
            shard_path = model_dir / "model.safetensors"
            save_file(state_dict, str(shard_path))
            (model_dir / "config.json").write_text(
                json.dumps({"image_token_id": img_tok}), encoding="utf-8"
            )

            # Build 4-stage llm + torch MLIR using FXToLLMDialectConverter for stateful stages
            seq_dim = torch.export.Dim("seq", min=2, max=64)
            sample_emb = torch.zeros((1, 6, hidden), dtype=torch.float32)
            sample_ids = torch.tensor([[1, img_tok, img_tok, img_tok, img_tok, 5]], dtype=torch.long)
            sample_pos = torch.zeros((4, 1, 6), dtype=torch.long)

            class _PrefillWrap(nn.Module):
                def __init__(self, m: nn.Module) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor):
                    return self.m(inputs_embeds=inputs_embeds, position_ids=position_ids)

            class _DecodeWrap(nn.Module):
                def __init__(self, m: nn.Module, head: nn.Module) -> None:
                    super().__init__()
                    self.m = m
                    self.head = head

                def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor):
                    return self.head(self.m(input_ids=input_ids, position_ids=position_ids))

            cfg = LLMExportConfig(model_name="mini_vlm_4stage")
            conv = FXToLLMDialectConverter(cfg)

            ep_lm = torch.export.export(
                _PrefillWrap(vlm.lm),
                (sample_emb, sample_pos),
                dynamic_shapes={"inputs_embeds": {1: seq_dim}, "position_ids": {2: seq_dim}},
                strict=False,
            )
            lm_mlir, lm_meta, lm_analysis = conv.convert_stage(
                ep_lm,
                stage_name="language_model",
                stage_role="prefill",
                output_port="hidden_states",
                time_axis=1,
                strip_param_prefix="m.",
                add_param_prefix="model.language_model.",
            )

            ep_dec = torch.export.export(
                _DecodeWrap(vlm.lm, vlm.lm_head),
                (sample_ids, sample_pos),
                dynamic_shapes={"input_ids": {1: seq_dim}, "position_ids": {2: seq_dim}},
                strict=False,
            )
            dec_mlir, dec_meta, _ = conv.convert_stage(
                ep_dec,
                stage_name="decode",
                stage_role="decode",
                output_port="logits",
                time_axis=1,
                strip_param_prefix="m.",
                add_param_prefix="model.language_model.",
                param_key_overrides={"model.language_model.head.weight": "lm_head.weight"},
            )

            vis_stage = "\n".join(
                [
                    "  llm.stage @image_encoder role = #llm.role<modality_encoder> (",
                    f"    %pixel_values : !torch.vtensor<[?,{pix_dim}],f32> {{llm.port = #llm.port<pixel_values>}},",
                    "    %grid_thw : !torch.vtensor<[?,3],si64> {llm.port = #llm.port<media_grid_thw>}",
                    "  ) -> (",
                    f"    !torch.vtensor<[?,{hidden}],f32> {{llm.port = #llm.port<modality_embeds>}}",
                    '  ) attributes {grid_merge_factor = 2 : i32, modality = "image"} {',
                    f'    %vw = llm.weight_ref "model.visual.proj.weight" : !llm.weight<[{hidden}, {pix_dim}], f32>',
                    f"    %vwt = builtin.unrealized_conversion_cast %vw : !llm.weight<[{hidden}, {pix_dim}], f32> to !torch.vtensor<[{hidden},{pix_dim}],f32>",
                    '    %vn = "torch.constant.none"() : () -> !torch.none',
                    f'    %vout = "torch.aten.linear"(%pixel_values, %vwt, %vn) : (!torch.vtensor<[?,{pix_dim}],f32>, !torch.vtensor<[{hidden},{pix_dim}],f32>, !torch.none) -> !torch.vtensor<[?,{hidden}],f32>',
                    f"    llm.return %vout : !torch.vtensor<[?,{hidden}],f32>",
                    "  }",
                ]
            )
            head_stage = "\n".join(
                [
                    "  llm.stage @lm_head role = #llm.role<lm_head> (",
                    f"    %hidden : !torch.vtensor<[?,{hidden}],f32> {{llm.port = #llm.port<hidden_states>}},",
                    "    %cu_seqlens : !torch.vtensor<[?],si32> {llm.port = #llm.port<batch_offset>}",
                    "  ) -> (",
                    f"    !torch.vtensor<[?,{vocab}],f32> {{llm.port = #llm.port<logits>}}",
                    "  ) {",
                    f'    %h_last = llm.token_select %hidden, %cu_seqlens <{{mode = "last_per_request"}}> : (!torch.vtensor<[?,{hidden}],f32>, !torch.vtensor<[?],si32>) -> !torch.vtensor<[?,{hidden}],f32>',
                    f'    %hw = llm.weight_ref "lm_head.weight" : !llm.weight<[{vocab}, {hidden}], f32>',
                    f"    %hwt = builtin.unrealized_conversion_cast %hw : !llm.weight<[{vocab}, {hidden}], f32> to !torch.vtensor<[{vocab},{hidden}],f32>",
                    '    %hn = "torch.constant.none"() : () -> !torch.none',
                    f'    %hout = "torch.aten.linear"(%h_last, %hwt, %hn) : (!torch.vtensor<[?,{hidden}],f32>, !torch.vtensor<[{vocab},{hidden}],f32>, !torch.none) -> !torch.vtensor<[?,{vocab}],f32>',
                    f"    llm.return %hout : !torch.vtensor<[?,{vocab}],f32>",
                    "  }",
                ]
            )
            full_mlir = "\n".join(
                [
                    "llm.model @mini_vlm_4stage <{",
                    f"  vocab_size = {vocab} : i64,",
                    f"  hidden_size = {hidden} : i64,",
                    '  weights_index = "assets/weights_index.json",',
                    "  profiles = [#llm.profile<prefill_max_batch = 1, decode_max_batch = 1, max_context_len = 64, speculative_tokens = 1>]",
                    "}> {",
                    "  llm.pipeline prefill = [@image_encoder, @language_model, @lm_head] decode = [@decode]",
                    "",
                    vis_stage,
                    "",
                    lm_mlir,
                    "",
                    head_stage,
                    "",
                    dec_mlir,
                    "}",
                ]
            )
            manifest = {
                "spec_version": "0.4",
                "model_name": "mini_vlm_4stage",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "weights_index": "assets/weights_index.json",
                "profiles": [p.to_dict() for p in cfg.profiles],
                "pipeline": {
                    "prefill_stages": ["image_encoder", "language_model", "lm_head"],
                    "decode_stages": ["decode"],
                },
                "stages": [
                    {
                        "name": "image_encoder",
                        "role": "modality_encoder",
                        "modality": "image",
                        "grid_merge_factor": 2,
                        "inputs": [
                            {"index": 0, "type": f"!torch.vtensor<[?,{pix_dim}],f32>", "port": "pixel_values"},
                            {"index": 1, "type": "!torch.vtensor<[?,3],si64>", "port": "media_grid_thw"},
                        ],
                        "outputs": [
                            {"index": 0, "type": f"!torch.vtensor<[?,{hidden}],f32>", "port": "modality_embeds"},
                        ],
                    },
                    lm_meta,
                    {
                        "name": "lm_head",
                        "role": "lm_head",
                        "inputs": [
                            {"index": 0, "type": f"!torch.vtensor<[?,{hidden}],f32>", "port": "hidden_states"},
                            {"index": 1, "type": "!torch.vtensor<[?],si32>", "port": "batch_offset"},
                        ],
                        "outputs": [
                            {"index": 0, "type": f"!torch.vtensor<[?,{vocab}],f32>", "port": "logits"},
                        ],
                    },
                    dec_meta,
                ],
                "state_table": [c.state_spec.to_dict() for c in lm_analysis.state_contracts],
            }
            weights_index = {
                "format": "safetensors",
                "source_dir": str(model_dir),
                "shards": [str(shard_path)],
                "weights": {
                    k: {"shard": str(shard_path), "shape": list(v.shape), "dtype": "f32"}
                    for k, v in state_dict.items()
                },
            }

            exp_dir = tmp_dir / "vlm_export"
            (exp_dir / "assets").mkdir(parents=True)
            (exp_dir / "mini_vlm_4stage.mlir").write_text(full_mlir, encoding="utf-8")
            (exp_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            (exp_dir / "assets" / "weights_index.json").write_text(
                json.dumps(weights_index, indent=2), encoding="utf-8"
            )

            # Verify 3D mRoPE builder on [1, img, img, img, img, 5] with grid (1, 4, 4), merge=2 -> 2x2=4 tokens
            grid_thw = np.array([[1, 4, 4]], dtype=np.int64)
            mrope_pos, next_rope = _build_mrope_position_ids(
                sample_ids.numpy(),
                pos_rows=4,
                start_seq_pos=0,
                start_rope_pos=0,
                image_grid_thw=grid_thw,
                image_token_id=img_tok,
                grid_merge_factor=2,
            )
            self.assertEqual(mrope_pos.shape, (4, 1, 6))
            np.testing.assert_array_equal(mrope_pos[0, 0], [0, 1, 2, 3, 4, 5])
            np.testing.assert_array_equal(mrope_pos[1, 0], [0, 1, 1, 1, 1, 3])
            np.testing.assert_array_equal(mrope_pos[2, 0], [0, 1, 1, 2, 2, 3])
            np.testing.assert_array_equal(mrope_pos[3, 0], [0, 1, 2, 1, 2, 3])
            self.assertEqual(next_rope, 4)

            # Compile all 4 stages + @__embed_tokens to llvm-cpu VMFB
            vmfb_cpu, _ = lower_and_compile_to_iree(
                exp_dir, options=IREELoweringOptions(max_cache_len=64, target_backend="llvm-cpu")
            )
            rt = IREELLMRuntime(exp_dir, vmfb_cpu, device="local-task", max_cache_len=64)
            self.assertTrue(rt.is_multimodal)

            # Verify multimodal prefill + 3 autoregressive decode steps match PyTorch exactly
            pix = torch.randn((4, pix_dim), dtype=torch.float32)
            iree_prefill = rt.prefill(
                sample_ids.numpy(), pixel_values=pix.numpy(), image_grid_thw=grid_thw
            )
            with torch.no_grad():
                pt_emb = vlm.lm.embed_tokens(sample_ids).clone()
                pt_emb[0, sample_ids[0] == img_tok] = vlm.vis_proj(pix)
                pt_last_logits = vlm.lm_head(vlm.lm(inputs_embeds=pt_emb)[:, -1:, :]).numpy()
            np.testing.assert_allclose(iree_prefill, pt_last_logits, rtol=1e-4, atol=1e-4)

            iree_gen = rt.generate_greedy(
                sample_ids.numpy(),
                max_new_tokens=3,
                pixel_values=pix.numpy(),
                image_grid_thw=grid_thw,
            )
            with torch.no_grad():
                cur_emb = pt_emb.clone()
                pt_gen: list[int] = []
                for _ in range(3):
                    nxt = int(torch.argmax(vlm.lm_head(vlm.lm(inputs_embeds=cur_emb))[0, -1]).item())
                    pt_gen.append(nxt)
                    nxt_emb = vlm.lm.embed_tokens(torch.tensor([[nxt]], dtype=torch.long))
                    cur_emb = torch.cat([cur_emb, nxt_emb], dim=1)
            self.assertEqual(iree_gen, pt_gen)

            # Also verify text-only path on the same VLM VMFB (no image)
            text_ids = torch.tensor([[2, 4, 6]], dtype=torch.long)
            iree_text_logits = rt.prefill(text_ids.numpy())
            rt.reset()
            iree_text_logits = rt.prefill(text_ids.numpy())
            with torch.no_grad():
                pt_text_last = vlm.lm_head(vlm.lm(input_ids=text_ids)[:, -1:, :]).numpy()
            np.testing.assert_allclose(iree_text_logits, pt_text_last, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
