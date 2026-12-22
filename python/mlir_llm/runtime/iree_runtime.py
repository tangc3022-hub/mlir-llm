"""Generic model-agnostic IREE production runtime driven solely by `llm_manifest.json`.

Implements the Section 6.2 generic execution loop:
  1. Loads `llm_manifest.json` and zero-copy mmaps external `.safetensors` shards via
     `iree.runtime.ParameterIndex` (scope `"model"`).
  2. Allocates device-resident KV cache `DeviceArray` buffers strictly from `state_table`.
  3. Executes `@prefill` once on prompt tokens and loops `@decode` step-by-step while
     keeping all KV cache buffers resident on the target IREE HAL device (`local-task`,
     `cuda`, `hip`, `vulkan`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np


def _mlir_dtype_to_np(dt: str) -> Any:
    return {
        "bf16": ml_dtypes.bfloat16,
        "f16": np.float16,
        "f32": np.float32,
        "i64": np.int64,
        "si64": np.int64,
        "i32": np.int32,
        "si32": np.int32,
    }[dt]


class IREELLMRuntime:
    """Zero-model-code generic LLM inference session backed by IREE Runtime."""

    def __init__(
        self,
        export_dir: str | Path,
        vmfb_path: str | Path,
        *,
        device: str = "local-task",
        max_cache_len: int = 512,
        parameter_scope: str = "model",
    ) -> None:
        import iree.runtime as ireert

        self.export_dir = Path(export_dir)
        self.vmfb_path = Path(vmfb_path)
        self.device_uri = device
        self.max_cache_len = max_cache_len
        self.parameter_scope = parameter_scope

        self.manifest: dict[str, Any] = json.loads(
            (self.export_dir / "llm_manifest.json").read_text(encoding="utf-8")
        )
        self.weights_index: dict[str, Any] = json.loads(
            (self.export_dir / self.manifest["weights_index"]).read_text(
                encoding="utf-8"
            )
        )
        self.model_name: str = self.manifest["model_name"]

        # 1. Mount external Safetensors shards zero-copy into IREE ParameterIndex
        self._config = ireert.Config(device)
        vm_instance = self._config.vm_instance
        param_index = ireert.ParameterIndex()
        for shard_path in self.weights_index.get("shards", []):
            param_index.load(str(shard_path))
        provider = param_index.create_provider(scope=parameter_scope)
        param_module = ireert.create_io_parameters_module(vm_instance, provider)
        hal_module = ireert.create_hal_module(vm_instance, self._config.device)
        code_module = ireert.VmModule.mmap(vm_instance, str(self.vmfb_path))

        self._ctx = ireert.SystemContext(
            vm_modules=[param_module, hal_module, code_module],
            config=self._config,
        )
        self._mod = getattr(self._ctx.modules, self.model_name)

        prefill_stages = self.manifest["pipeline"]["prefill_stages"]
        decode_stages = self.manifest["pipeline"]["decode_stages"]
        self._prefill_fn = self._mod[prefill_stages[0]]
        self._decode_fn = self._mod[decode_stages[0]]

        # 2. Allocate device-resident state buffers from `state_table`
        self.cur_pos: int = 0
        self._states: list[Any] = []
        self.reset()

    def reset(self) -> None:
        """Resets sequence cursor and allocates clean device-resident KV state buffers."""
        import iree.runtime as ireert

        self.cur_pos = 0
        self._states = []
        dev = self._config.device
        for entry in self.manifest["state_table"]:
            if entry["kind"] != "kv_cache":
                raise NotImplementedError(
                    f"Tier 1 IREE runtime currently supports kv_cache states, got {entry['kind']!r}"
                )
            heads = int(entry["heads"])
            head_dim = int(entry["head_dim"])
            np_dt = _mlir_dtype_to_np(entry["dtype"])
            zeros = np.zeros(
                (2, 1, heads, self.max_cache_len, head_dim), dtype=np_dt
            )
            self._states.append(ireert.asdevicearray(dev, zeros))

    @staticmethod
    def _logits_to_f32(dev_array: Any) -> np.ndarray:
        host = np.asarray(dev_array.to_host())
        return host.astype(np.float32)

    def prefill(
        self,
        input_ids: np.ndarray | list[int],
        position_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Executes `@prefill` on prompt tokens and returns float32 logits `[1, seq, vocab]`."""
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        seq_len = ids.shape[1]
        if position_ids is None:
            pos = np.arange(
                self.cur_pos, self.cur_pos + seq_len, dtype=np.int64
            )[None, :]
        else:
            pos = np.asarray(position_ids, dtype=np.int64)

        outputs = self._prefill_fn(ids, pos, int(self.cur_pos), *self._states)
        logits_dev = outputs[0]
        self._states = list(outputs[1:])
        self.cur_pos += seq_len
        return self._logits_to_f32(logits_dev)

    def decode_step(
        self,
        token_id: int | np.ndarray,
        position_id: int | None = None,
    ) -> np.ndarray:
        """Executes a single `@decode` step with device-resident KV caches."""
        if isinstance(token_id, (int, np.integer)):
            ids = np.array([[int(token_id)]], dtype=np.int64)
        else:
            ids = np.asarray(token_id, dtype=np.int64).reshape(1, -1)
        pos_val = self.cur_pos if position_id is None else int(position_id)
        pos = np.array([[pos_val]], dtype=np.int64)

        outputs = self._decode_fn(ids, pos, int(self.cur_pos), *self._states)
        logits_dev = outputs[0]
        self._states = list(outputs[1:])
        self.cur_pos += ids.shape[1]
        return self._logits_to_f32(logits_dev)

    def generate_greedy(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 16,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Runs full prefill + autoregressive greedy decoding and returns generated token IDs."""
        self.reset()
        logits = self.prefill(prompt_ids)
        next_tok = int(np.argmax(logits[0, -1]))
        generated = [next_tok]
        if eos_token_id is not None and next_tok == eos_token_id:
            return generated

        for _ in range(max_new_tokens - 1):
            step_logits = self.decode_step(next_tok)
            next_tok = int(np.argmax(step_logits[0, -1]))
            generated.append(next_tok)
            if eos_token_id is not None and next_tok == eos_token_id:
                break
        return generated
