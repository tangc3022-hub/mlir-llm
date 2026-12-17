"""Unit tests for the mlir_llm Python exporter architecture (no GPU/weights required)."""

from __future__ import annotations

import json
import types
import unittest

from mlir_llm.config import DynamicProfile, FFNKind, LLMExportConfig, MixerKind, StageRole
from mlir_llm.frontend.transformers_bridge import infer_stage_role, infer_state_table_from_config
from mlir_llm.ir.builder import LLMModelIRBuilder, StageIRArtifact
from mlir_llm.passes.interception import default_interception_plan


class TestExporterStructure(unittest.TestCase):
    def test_stage_role_mapping_matches_transformers(self) -> None:
        self.assertEqual(infer_stage_role("prefill"), (StageRole.PREFILL, None))
        self.assertEqual(infer_stage_role("language_model"), (StageRole.PREFILL, None))
        self.assertEqual(infer_stage_role("decode"), (StageRole.DECODE, None))
        self.assertEqual(infer_stage_role("lm_head"), (StageRole.LM_HEAD, None))
        self.assertEqual(
            infer_stage_role("multi_modal_projector"), (StageRole.PROJECTOR, None)
        )
        self.assertEqual(
            infer_stage_role("image_encoder"), (StageRole.MODALITY_ENCODER, "image")
        )
        self.assertEqual(
            infer_stage_role("audio_encoder"), (StageRole.MODALITY_ENCODER, "audio")
        )

    def test_hybrid_state_table_inference(self) -> None:
        fake_cfg = types.SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
            hidden_size=3584,
            head_dim=128,
            num_experts=64,
            layer_types=["gdn", "full_attention"],
            linear_num_value_heads=16,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
        )
        layers = infer_state_table_from_config(fake_cfg)
        self.assertEqual(len(layers), 2)
        self.assertEqual(layers[0].mixer, MixerKind.GDN)
        self.assertEqual(layers[0].ffn_kind, FFNKind.ROUTED_MOE)
        self.assertEqual([s.kind for s in layers[0].states], ["recurrent_state", "conv_state"])
        self.assertEqual(
            layers[0].states[0].to_mlir_type(),
            "!llm.recurrent_state<mode = gdn, shape = [16, 128, 128], dtype = f32>",
        )
        self.assertEqual(layers[1].mixer, MixerKind.GQA)
        self.assertEqual([s.kind for s in layers[1].states], ["kv_cache"])
        self.assertEqual(
            layers[1].states[0].to_mlir_type(),
            "!llm.kv_cache<mode = dense, heads = 4, head_dim = 128, dtype = bf16>",
        )

    def test_multimodal_pipeline_and_manifest_generation(self) -> None:
        cfg = LLMExportConfig(
            model_name="hybrid_vlm_moe",
            profiles=[DynamicProfile(prefill_max_batch=4, decode_max_batch=16)],
        )
        fake_hf = types.SimpleNamespace(
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            hidden_size=1024,
            head_dim=128,
        )
        builder = LLMModelIRBuilder(
            cfg,
            vocab_size=32000,
            hidden_size=1024,
            layers=infer_state_table_from_config(fake_hf),
        )
        builder.add_stage(
            StageIRArtifact("image_encoder", StageRole.MODALITY_ENCODER, "module {}", modality="image")
        )
        builder.add_stage(
            StageIRArtifact("multi_modal_projector", StageRole.PROJECTOR, "module {}")
        )
        builder.add_stage(
            StageIRArtifact("language_model", StageRole.PREFILL, "module {}")
        )
        builder.add_stage(StageIRArtifact("lm_head", StageRole.LM_HEAD, "module {}"))
        builder.add_stage(StageIRArtifact("decode", StageRole.DECODE, "module {}"))

        manifest = json.loads(builder.build_manifest_json())
        self.assertEqual(manifest["spec_version"], "0.4")
        self.assertEqual(
            manifest["pipeline"]["prefill_stages"],
            ["image_encoder", "multi_modal_projector", "language_model", "lm_head"],
        )
        self.assertEqual(manifest["pipeline"]["decode_stages"], ["decode"])
        self.assertEqual(len(manifest["state_table"]), 1)

        mlir_text = builder.build_mlir()
        self.assertIn("llm.model @hybrid_vlm_moe", mlir_text)
        self.assertIn(
            "llm.pipeline prefill = [@image_encoder, @multi_modal_projector, @language_model, @lm_head] decode = [@decode]",
            mlir_text,
        )

    def test_default_interception_plan(self) -> None:
        plan = default_interception_plan()
        self.assertEqual(plan.match_module("Qwen3MoeSparseMoeBlock").llm_op_name, "llm.moe")
        self.assertEqual(plan.match_module("LlamaDecoderLayer").llm_op_name, "llm.layer")
        self.assertEqual(plan.match_module("Qwen2RMSNorm").llm_op_name, "llm.rms_norm")


if __name__ == "__main__":
    unittest.main()
