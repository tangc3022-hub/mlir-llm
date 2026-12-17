"""High-level `LLMExporter` orchestrating Transformers decomposition and Torch-MLIR import."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LLMExportConfig, LayerSpec
from .frontend.torch_mlir_bridge import TorchMLIRImportOptions, TorchMLIRImporter
from .frontend.transformers_bridge import (
    decompose_transformers_model,
    infer_state_table_from_config,
)
from .ir.builder import LLMModelIRBuilder, StageIRArtifact
from .passes.interception import InterceptionPlan, default_interception_plan


@dataclass
class LLMExportResult:
    """Artifacts produced by `LLMExporter.export_for_generation`."""

    mlir_ir: str
    manifest: dict[str, Any]
    manifest_json: str
    stages: list[StageIRArtifact]
    layers: list[LayerSpec]

    def save(self, output_dir: str | Path) -> tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mlir_path = out / f"{self.manifest['model_name']}.mlir"
        manifest_path = out / "llm_manifest.json"
        mlir_path.write_text(self.mlir_ir, encoding="utf-8")
        manifest_path.write_text(self.manifest_json, encoding="utf-8")
        return mlir_path, manifest_path


class LLMExporter:
    """Exports a Hugging Face Transformers model to nested `llm` + `torch` Dialect MLIR.

    Pipeline:
      1. `transformers.exporters.utils.decompose_for_generation` -> stage submodels.
      2. Inspect model config -> per-layer heterogeneous `StateSpec` table.
      3. Intercept high-level LLM boundaries (`llm.layer`, `llm.moe`, `llm.attention`, etc.).
      4. Convert each stage's PyTorch computation graph via `torch-mlir` (`FxImporter` /
         `torch_mlir.fx.export_and_import`) to `torch` Dialect IR.
      5. Assemble `llm.model` + `llm.pipeline` + `llm_manifest.json`.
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

    def export_for_generation(
        self,
        model: Any,
        sample_inputs: dict[str, Any],
        *,
        generation_config: Any = None,
    ) -> LLMExportResult:
        """Runs the end-to-end Transformers -> Torch-MLIR -> LLM Dialect export."""
        hf_config = getattr(model, "config", None)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        vocab_size = int(getattr(text_cfg, "vocab_size", 0))
        hidden_size = int(getattr(text_cfg, "hidden_size", 0))
        layers = infer_state_table_from_config(hf_config) if hf_config is not None else []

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
            torch_ir = self.torch_mlir_importer.export_and_import_module(
                comp.module,
                kwargs=comp.sample_inputs,
                func_name=comp.name,
            )
            builder.add_stage(
                StageIRArtifact(
                    name=comp.name,
                    role=comp.role,
                    modality=comp.modality,
                    torch_mlir_ir=torch_ir,
                )
            )

        return LLMExportResult(
            mlir_ir=builder.build_mlir(),
            manifest=builder.build_manifest(),
            manifest_json=builder.build_manifest_json(),
            stages=builder.stages,
            layers=layers,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlir-llm-export",
        description="Export a Hugging Face Transformers model to nested `llm` + `torch` MLIR.",
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    parser.add_argument("--output-dir", required=True, help="Directory to write MLIR and llm_manifest.json")
    parser.add_argument("--prompt", default="Hello MLIR-LLM", help="Sample prompt for tracing")
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    sample_inputs = dict(tokenizer(args.prompt, return_tensors="pt"))

    exporter = LLMExporter(LLMExportConfig(model_name=Path(args.model).name.replace("-", "_")))
    result = exporter.export_for_generation(model, sample_inputs)
    mlir_path, manifest_path = result.save(args.output_dir)
    print(f"Exported MLIR: {mlir_path}")
    print(f"Exported Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
