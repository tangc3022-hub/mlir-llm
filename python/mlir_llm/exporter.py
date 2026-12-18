"""High-level `LLMExporter` orchestrating Transformers decomposition and Torch-MLIR import."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LLMExportConfig, LayerSpec
from .frontend.torch_mlir_bridge import TorchMLIRImportOptions, TorchMLIRImporter
from .frontend.transformers_bridge import (
    build_weights_index,
    decompose_transformers_model,
    infer_state_table_from_config,
    mlir_dtype_from_str,
)
from .ir.builder import LLMModelIRBuilder, LayerIRSubgraphs, StageIRArtifact
from .passes.interception import InterceptionPlan, default_interception_plan


def _make_qkv_wrapper(attn_module: Any) -> Any:
    import torch

    class _QKVProj(torch.nn.Module):
        def __init__(self, attn: Any) -> None:
            super().__init__()
            self.q_proj = attn.q_proj
            self.k_proj = attn.k_proj
            self.v_proj = attn.v_proj

        def forward(self, x: torch.Tensor):
            return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    return _QKVProj(attn_module)


def _make_oproj_residual_wrapper(o_proj_module: Any) -> Any:
    import torch

    class _OProjResidual(torch.nn.Module):
        def __init__(self, o_proj: Any) -> None:
            super().__init__()
            self.o_proj = o_proj

        def forward(self, attn_out: torch.Tensor, residual: torch.Tensor):
            return residual + self.o_proj(attn_out)

    return _OProjResidual(o_proj_module)


def _make_mlp_residual_wrapper(mlp_module: Any) -> Any:
    import torch

    class _MLPResidual(torch.nn.Module):
        def __init__(self, mlp: Any) -> None:
            super().__init__()
            self.gate_proj = mlp.gate_proj
            self.up_proj = mlp.up_proj
            self.down_proj = mlp.down_proj
            self.act_fn = mlp.act_fn

        def forward(self, x: torch.Tensor, residual: torch.Tensor):
            return residual + self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    return _MLPResidual(mlp_module)


@dataclass
class LLMExportResult:
    """Artifacts produced by `LLMExporter.export_for_generation`."""

    mlir_ir: str
    manifest: dict[str, Any]
    manifest_json: str
    weights_index: dict[str, Any]
    stages: list[StageIRArtifact]
    layers: list[LayerSpec]

    def save(self, output_dir: str | Path) -> tuple[Path, Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mlir_path = out / f"{self.manifest['model_name']}.mlir"
        manifest_path = out / "llm_manifest.json"
        weights_index_rel = Path(self.manifest["weights_index"])
        weights_index_path = out / weights_index_rel
        weights_index_path.parent.mkdir(parents=True, exist_ok=True)

        mlir_path.write_text(self.mlir_ir, encoding="utf-8")
        manifest_path.write_text(self.manifest_json, encoding="utf-8")
        weights_index_path.write_text(
            json.dumps(self.weights_index, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return mlir_path, manifest_path, weights_index_path


class LLMExporter:
    """Exports a Hugging Face Transformers model to nested `llm` + `torch` Dialect MLIR.

    Pipeline:
      1. `transformers.exporters.utils.decompose_for_generation` -> stage submodels.
      2. Inspect model config -> per-layer heterogeneous `StateSpec` table.
      3. Intercept high-level LLM boundaries (`llm.layer`, `llm.rms_norm`, `llm.rope`,
         `llm.attention`, `llm.state_update`, `llm.embedding`, `llm.token_select`).
      4. Convert intra-layer PyTorch computation graphs (Q/K/V projections, O-proj +
         residual, MLP + residual, `lm_head`) via `torch-mlir` (`FxImporter.import_stateless_graph`)
         into nested `torch.aten.*` IR with external `llm.weight_ref` bindings.
      5. Assemble `llm.model` + `llm.pipeline` + `llm_manifest.json` + `weights_index.json`.
    """

    def __init__(
        self,
        config: LLMExportConfig | None = None,
        *,
        interception_plan: InterceptionPlan | None = None,
        torch_mlir_importer: TorchMLIRImporter | None = None,
    ) -> None:
        self.config = config or LLMExportConfig()
        self.interception_plan = interception_plan or default_interception_plan(
            emit_torch_fallback_regions=self.config.emit_optional_torch_fallback_regions
        )
        self.torch_mlir_importer = torch_mlir_importer or TorchMLIRImporter(
            TorchMLIRImportOptions(output_type=self.config.torch_mlir_output_type)
        )

    def _export_structured_causal_stage(
        self,
        comp: Any,
        *,
        layers: list[LayerSpec],
        hf_config: Any,
        weights_index: dict[str, Any],
    ) -> StageIRArtifact:
        import torch

        text_cfg = getattr(hf_config, "text_config", hf_config)
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        rms_eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))
        max_ctx = max(p.max_context_len for p in self.config.profiles)

        backbone = getattr(comp.module, "model", comp.module)
        lm_head = getattr(comp.module, "lm_head", None)
        first_param = next(comp.module.parameters())
        pt_dtype = first_param.dtype
        mlir_dtype = mlir_dtype_from_str(pt_dtype)

        sample_h = torch.zeros((4, hidden_size), dtype=pt_dtype)
        seq_dim = torch.export.Dim("seq", min=1, max=max_ctx)

        layer_subgraphs: list[LayerIRSubgraphs] = []
        for layer_spec, layer_mod in zip(layers, backbone.layers):
            idx = layer_spec.index
            attn_mod = layer_mod.self_attn
            mlp_mod = layer_mod.mlp

            qkv_wrapper = _make_qkv_wrapper(attn_mod)
            qkv_key = (
                "qkv",
                tuple(tuple(p.shape) for _, p in qkv_wrapper.named_parameters()),
                str(pt_dtype),
            )
            qkv_frag = self.torch_mlir_importer.import_stateless_module(
                qkv_wrapper,
                (sample_h,),
                dynamic_shapes={"x": {0: seq_dim}},
                func_name=f"layer{idx}_qkv",
                cache_key=qkv_key,
            )

            q_out_dim = attn_mod.q_proj.weight.shape[0]
            sample_q = torch.zeros((4, q_out_dim), dtype=pt_dtype)
            oproj_wrapper = _make_oproj_residual_wrapper(attn_mod.o_proj)
            oproj_key = (
                "oproj",
                tuple(tuple(p.shape) for _, p in oproj_wrapper.named_parameters()),
                str(pt_dtype),
            )
            oproj_frag = self.torch_mlir_importer.import_stateless_module(
                oproj_wrapper,
                (sample_q, sample_h),
                dynamic_shapes={"attn_out": {0: seq_dim}, "residual": {0: seq_dim}},
                func_name=f"layer{idx}_oproj",
                cache_key=oproj_key,
            )

            mlp_wrapper = _make_mlp_residual_wrapper(mlp_mod)
            mlp_key = (
                "mlp",
                tuple(tuple(p.shape) for _, p in mlp_wrapper.named_parameters()),
                type(mlp_mod.act_fn).__name__,
                str(pt_dtype),
            )
            mlp_frag = self.torch_mlir_importer.import_stateless_module(
                mlp_wrapper,
                (sample_h, sample_h),
                dynamic_shapes={"x": {0: seq_dim}, "residual": {0: seq_dim}},
                func_name=f"layer{idx}_mlp",
                cache_key=mlp_key,
            )

            layer_subgraphs.append(
                LayerIRSubgraphs(
                    layer_spec=layer_spec,
                    qkv_fragment=qkv_frag,
                    qkv_param_prefix=f"model.layers.{idx}.self_attn",
                    o_proj_fragment=oproj_frag,
                    o_proj_param_prefix=f"model.layers.{idx}.self_attn",
                    mlp_fragment=mlp_frag,
                    mlp_param_prefix=f"model.layers.{idx}.mlp",
                    input_norm_key=f"model.layers.{idx}.input_layernorm.weight",
                    post_attn_norm_key=f"model.layers.{idx}.post_attention_layernorm.weight",
                    rms_norm_eps=rms_eps,
                )
            )

        lm_head_key = (
            "lm_head.weight"
            if "lm_head.weight" in weights_index.get("weights", {})
            else "model.embed_tokens.weight"
        )
        lm_head_frag = self.torch_mlir_importer.import_stateless_module(
            lm_head,
            (sample_h,),
            dynamic_shapes={"input": {0: seq_dim}},
            func_name=f"{comp.name}_lm_head",
            cache_key=("lm_head", tuple(lm_head.weight.shape), str(pt_dtype)),
        )

        return StageIRArtifact(
            name=comp.name,
            role=comp.role,
            modality=comp.modality,
            layer_subgraphs=layer_subgraphs,
            lm_head_fragment=lm_head_frag,
            lm_head_weight_key=lm_head_key,
            embed_weight_key="model.embed_tokens.weight",
            final_norm_key="model.norm.weight",
            final_norm_eps=rms_eps,
            hidden_dtype=mlir_dtype,
            position_dims=3 if getattr(text_cfg, "use_mrope", False) else 1,
        )

    def export_for_generation(
        self,
        model: Any,
        sample_inputs: dict[str, Any],
        *,
        generation_config: Any = None,
        model_path: str | Path | None = None,
    ) -> LLMExportResult:
        """Runs the end-to-end Transformers -> Torch-MLIR -> LLM Dialect export."""
        hf_config = getattr(model, "config", None)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        vocab_size = int(getattr(text_cfg, "vocab_size", 0))
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        first_param = next(model.parameters(), None)
        resolved_dtype = (
            mlir_dtype_from_str(first_param.dtype) if first_param is not None else "bf16"
        )
        layers = (
            infer_state_table_from_config(hf_config, dtype=resolved_dtype)
            if hf_config is not None
            else []
        )
        weights_index = build_weights_index(model, model_path=model_path)

        components = decompose_transformers_model(
            model,
            sample_inputs,
            generation_config=generation_config,
            multi_token_decode=self.config.multi_token_decode,
        )

        builder = LLMModelIRBuilder(
            self.config,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            layers=layers,
        )

        for comp in components:
            backbone = getattr(comp.module, "model", comp.module)
            if (
                self.config.preserve_layer_regions
                and hasattr(backbone, "layers")
                and getattr(comp.module, "lm_head", None) is not None
            ):
                stage_artifact = self._export_structured_causal_stage(
                    comp,
                    layers=layers,
                    hf_config=hf_config,
                    weights_index=weights_index,
                )
            else:
                torch_ir = self.torch_mlir_importer.export_and_import_module(
                    comp.module,
                    kwargs=comp.sample_inputs,
                    func_name=comp.name,
                )
                stage_artifact = StageIRArtifact(
                    name=comp.name,
                    role=comp.role,
                    modality=comp.modality,
                    torch_mlir_ir=torch_ir,
                )
            builder.add_stage(stage_artifact)

        mlir_ir = builder.build_mlir()
        manifest = builder.build_manifest()
        manifest_json = builder.build_manifest_json()

        return LLMExportResult(
            mlir_ir=mlir_ir,
            manifest=manifest,
            manifest_json=manifest_json,
            weights_index=weights_index,
            stages=builder.stages,
            layers=layers,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlir-llm-export",
        description="Export a Hugging Face Transformers model to nested `llm` + `torch` MLIR.",
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write MLIR, llm_manifest.json, and assets/weights_index.json",
    )
    parser.add_argument("--prompt", default="Hello MLIR-LLM", help="Sample prompt for tracing")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model precision for tracing",
    )
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pt_dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=pt_dtype, use_kernels=False
    )
    model.eval()
    sample_inputs = dict(tokenizer(args.prompt, return_tensors="pt"))

    sanitized_name = (
        Path(args.model).name.lower().replace("-", "_").replace(".", "_")
    )
    exporter = LLMExporter(LLMExportConfig(model_name=sanitized_name))
    result = exporter.export_for_generation(
        model, sample_inputs, model_path=args.model
    )
    mlir_path, manifest_path, weights_path = result.save(args.output_dir)
    print(f"Exported MLIR:          {mlir_path}")
    print(f"Exported Manifest:      {manifest_path}")
    print(f"Exported Weights Index: {weights_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
