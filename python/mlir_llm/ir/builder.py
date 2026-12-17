"""Assembles nested `llm` + `torch` Dialect MLIR modules and `llm_manifest.json`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..config import LLMExportConfig, LayerSpec, StageRole


@dataclass
class StageIRArtifact:
    """Imported stage metadata paired with its nested `torch` Dialect MLIR payload."""

    name: str
    role: StageRole
    torch_mlir_ir: str
    modality: str | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)


class LLMModelIRBuilder:
    """Constructs the outer `llm.model` container, `llm.pipeline`, and `llm_manifest.json`."""

    def __init__(
        self,
        config: LLMExportConfig,
        *,
        vocab_size: int,
        hidden_size: int,
        layers: list[LayerSpec],
    ) -> None:
        self.config = config
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.layers = layers
        self.stages: list[StageIRArtifact] = []

    def add_stage(self, stage: StageIRArtifact) -> None:
        self.stages.append(stage)

    def build_pipeline_order(self) -> tuple[list[str], list[str]]:
        """Derives declarative `prefill_stages` and `decode_stages` per spec Section 3.3."""
        encoders = [s.name for s in self.stages if s.role == StageRole.MODALITY_ENCODER]
        projectors = [s.name for s in self.stages if s.role == StageRole.PROJECTOR]
        prefills = [s.name for s in self.stages if s.role == StageRole.PREFILL]
        lm_heads = [s.name for s in self.stages if s.role == StageRole.LM_HEAD]
        decodes = [s.name for s in self.stages if s.role == StageRole.DECODE]

        prefill_pipeline = encoders + projectors + prefills + lm_heads
        decode_pipeline = list(decodes)
        return prefill_pipeline, decode_pipeline

    def build_manifest(self) -> dict[str, Any]:
        """Generates the standardized `llm_manifest.json` compiler-runtime contract."""
        prefill_pipeline, decode_pipeline = self.build_pipeline_order()
        state_table = [
            state.to_dict() for layer in self.layers for state in layer.states
        ]
        return {
            "spec_version": "0.4",
            "model_name": self.config.model_name,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "weights_index": self.config.weights_index,
            "profiles": [p.to_dict() for p in self.config.profiles],
            "pipeline": {
                "prefill_stages": prefill_pipeline,
                "decode_stages": decode_pipeline,
            },
            "stages": [
                {
                    "name": s.name,
                    "role": s.role.value,
                    **({"modality": s.modality} if s.modality else {}),
                    "inputs": s.inputs,
                    "outputs": s.outputs,
                }
                for s in self.stages
            ],
            "state_table": state_table,
        }

    def build_manifest_json(self) -> str:
        return json.dumps(self.build_manifest(), indent=2, ensure_ascii=False) + "\n"

    def build_mlir(self) -> str:
        """Emits the top-level `llm.model` MLIR module wrapping nested `torch` payloads."""
        prefill_pipeline, decode_pipeline = self.build_pipeline_order()
        profiles_str = ", ".join(p.to_mlir_attr() for p in self.config.profiles)
        prefill_syms = ", ".join(f"@{name}" for name in prefill_pipeline)
        decode_syms = ", ".join(f"@{name}" for name in decode_pipeline)

        lines: list[str] = [
            f"llm.model @{self.config.model_name} <{{",
            f"  vocab_size = {self.vocab_size} : i64,",
            f"  hidden_size = {self.hidden_size} : i64,",
            f'  weights_index = "{self.config.weights_index}",',
            f"  profiles = [{profiles_str}]",
            "}> {",
            f"  llm.pipeline prefill = [{prefill_syms}] decode = [{decode_syms}]",
            "",
        ]

        for stage in self.stages:
            modality_comment = (
                f" // modality={stage.modality}" if stage.modality else ""
            )
            lines.append(
                f"  // Stage @{stage.name} (role = #llm.role<{stage.role.value}>){modality_comment}"
            )
            indented_ir = "\n".join(
                f"  // {row}" if row.strip() else ""
                for row in stage.torch_mlir_ir.splitlines()
            )
            lines.append(f"  // --- nested torch dialect IR (imported via torch-mlir) ---")
            if indented_ir:
                lines.append(indented_ir)
            lines.append("")

        lines.append("}")
        return "\n".join(lines) + "\n"
