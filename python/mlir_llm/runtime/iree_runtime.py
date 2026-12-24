"""Generic model-agnostic IREE production runtime driven solely by `llm_manifest.json`.

Implements the Section 6.2 generic execution loop for both text-only LLMs and
multimodal VLMs:
  1. Loads `llm_manifest.json` and zero-copy mmaps external `.safetensors` shards via
     `iree.runtime.ParameterIndex` (scope `"model"`).
  2. Allocates device-resident KV cache `DeviceArray` buffers strictly from `state_table`.
  3. Orchestrates the manifest-declared `pipeline.prefill_stages` (e.g. pure-text
     `[@prefill]` or multimodal `[@image_encoder, (optional @projector),
     @language_model, @lm_head]`) with automatic 1D RoPE / 3D mRoPE `position_ids`
     construction, and loops `pipeline.decode_stages` (`@decode`) while keeping all
     KV cache buffers resident on the target IREE HAL device (`local-task`, `cuda`,
     `hip`, `vulkan`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np


_VTENSOR_SPEC_RE = re.compile(r"^!torch\.vtensor<\[([^\]]*)\],([^>]+)>$")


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


def _parse_vtensor_spec(ty: str) -> tuple[list[str], str]:
    m = _VTENSOR_SPEC_RE.match(ty.strip())
    if not m:
        return [], "bf16"
    dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
    return dims, m.group(2).strip()


def _position_rows_from_stage(stage_meta: dict[str, Any] | None) -> int:
    if not stage_meta:
        return 1
    for inp in stage_meta.get("inputs", []):
        if inp.get("port") == "position_ids":
            dims, _ = _parse_vtensor_spec(inp.get("type", ""))
            if len(dims) == 3 and dims[0].isdigit():
                return int(dims[0])
            return 1
    return 1


def _build_mrope_position_ids(
    input_ids: np.ndarray,
    *,
    pos_rows: int,
    start_seq_pos: int,
    start_rope_pos: int,
    image_grid_thw: np.ndarray | None = None,
    image_token_id: int | None = None,
    grid_merge_factor: int = 2,
) -> tuple[np.ndarray, int]:
    """Constructs 3D mRoPE `position_ids` (`[3, 1, seq]` or `[4, 1, seq]`).

    Returns `(position_ids, next_rope_pos)`.
    """
    seq_len = int(input_ids.shape[1])
    if image_grid_thw is None or image_token_id is None or int(np.sum(input_ids[0] == image_token_id)) == 0:
        rope_1d = np.arange(start_rope_pos, start_rope_pos + seq_len, dtype=np.int64)
        if pos_rows == 4:
            text_1d = np.arange(start_seq_pos, start_seq_pos + seq_len, dtype=np.int64)
            pos = np.stack([text_1d, rope_1d, rope_1d, rope_1d], axis=0)[:, None, :]
        else:
            pos = np.broadcast_to(rope_1d[None, None, :], (pos_rows, 1, seq_len)).copy()
        return pos, start_rope_pos + seq_len

    ids_1d = input_ids[0]
    grids = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    t_list: list[np.ndarray] = []
    h_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    st_idx = start_rope_pos
    img_idx = 0
    cursor = 0
    while cursor < seq_len:
        if int(ids_1d[cursor]) == int(image_token_id) and img_idx < len(grids):
            t_raw, h_raw, w_raw = (int(grids[img_idx, 0]), int(grids[img_idx, 1]), int(grids[img_idx, 2]))
            img_idx += 1
            llm_t = t_raw
            llm_h = max(1, h_raw // grid_merge_factor)
            llm_w = max(1, w_raw // grid_merge_factor)
            n_img = llm_t * llm_h * llm_w
            gt, gh, gw = np.meshgrid(
                np.arange(llm_t, dtype=np.int64),
                np.arange(llm_h, dtype=np.int64),
                np.arange(llm_w, dtype=np.int64),
                indexing="ij",
            )
            t_list.append(gt.reshape(-1) + st_idx)
            h_list.append(gh.reshape(-1) + st_idx)
            w_list.append(gw.reshape(-1) + st_idx)
            st_idx += max(llm_t, llm_h, llm_w)
            cursor += n_img
        else:
            # Scan contiguous non-image text run
            run_end = cursor + 1
            while run_end < seq_len and int(ids_1d[run_end]) != int(image_token_id):
                run_end += 1
            run_len = run_end - cursor
            run_pos = np.arange(st_idx, st_idx + run_len, dtype=np.int64)
            t_list.append(run_pos)
            h_list.append(run_pos)
            w_list.append(run_pos)
            st_idx += run_len
            cursor = run_end

    mrope_t = np.concatenate(t_list, axis=0)
    mrope_h = np.concatenate(h_list, axis=0)
    mrope_w = np.concatenate(w_list, axis=0)
    if pos_rows == 4:
        text_1d = np.arange(start_seq_pos, start_seq_pos + seq_len, dtype=np.int64)
        pos = np.stack([text_1d, mrope_t, mrope_h, mrope_w], axis=0)[:, None, :]
    else:
        pos = np.stack([mrope_t, mrope_h, mrope_w], axis=0)[:, None, :]
    return pos, st_idx


class IREELLMRuntime:
    """Zero-model-code generic LLM / VLM inference session backed by IREE Runtime."""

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

        # Optional model metadata (e.g. image_token_id) from source config.json
        self.image_token_id: int | None = None
        source_dir = self.weights_index.get("source_dir")
        if source_dir:
            cfg_path = Path(source_dir) / "config.json"
            if cfg_path.is_file():
                try:
                    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if "image_token_id" in hf_cfg:
                        self.image_token_id = int(hf_cfg["image_token_id"])
                except Exception:
                    pass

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

        # 2. Discover pipeline stages strictly from `llm_manifest.json`
        stages_by_name: dict[str, dict[str, Any]] = {
            s["name"]: s for s in self.manifest.get("stages", []) if "name" in s
        }
        prefill_stages = self.manifest["pipeline"]["prefill_stages"]
        decode_stages = self.manifest["pipeline"]["decode_stages"]

        self._modality_encoders: dict[str, tuple[dict[str, Any], Any]] = {}
        self._projector_stage: tuple[dict[str, Any], Any] | None = None
        self._prefill_meta: dict[str, Any] | None = None
        self._prefill_fn: Any = None
        self._lm_head_meta: dict[str, Any] | None = None
        self._lm_head_fn: Any = None

        for sname in prefill_stages:
            smeta = stages_by_name.get(sname, {})
            role = smeta.get("role")
            if role == "modality_encoder":
                mod_kind = smeta.get("modality", "image")
                self._modality_encoders[mod_kind] = (smeta, self._mod[sname])
            elif role == "projector":
                self._projector_stage = (smeta, self._mod[sname])
            elif role == "lm_head":
                self._lm_head_meta = smeta
                self._lm_head_fn = self._mod[sname]
            elif role == "prefill":
                self._prefill_meta = smeta
                self._prefill_fn = self._mod[sname]

        if self._prefill_fn is None:
            self._prefill_meta = stages_by_name.get(prefill_stages[0], {})
            self._prefill_fn = self._mod[prefill_stages[0]]

        self._decode_meta: dict[str, Any] | None = None
        self._decode_fn: Any = None
        for sname in decode_stages:
            smeta = stages_by_name.get(sname, {})
            if smeta.get("role") == "decode":
                self._decode_meta = smeta
                self._decode_fn = self._mod[sname]
                break
        if self._decode_fn is None:
            self._decode_meta = stages_by_name.get(decode_stages[0], {})
            self._decode_fn = self._mod[decode_stages[0]]

        # Optional on-device zero-copy embedding helper emitted for VLM pipelines
        try:
            self._embed_fn: Any = self._mod["__embed_tokens"]
        except (KeyError, AttributeError):
            self._embed_fn = None

        self._prefill_pos_rows = _position_rows_from_stage(self._prefill_meta)
        self._decode_pos_rows = _position_rows_from_stage(self._decode_meta)
        self._prefill_expects_embeds = bool(
            self._prefill_meta
            and self._prefill_meta.get("inputs")
            and self._prefill_meta["inputs"][0].get("port") == "hidden_states"
        )
        self._prefill_outputs_hidden = bool(
            self._prefill_meta
            and self._prefill_meta.get("outputs")
            and self._prefill_meta["outputs"][0].get("port") == "hidden_states"
        )
        self._decode_outputs_hidden = bool(
            self._decode_meta
            and self._decode_meta.get("outputs")
            and self._decode_meta["outputs"][0].get("port") == "hidden_states"
        )

        # 3. Allocate device-resident state buffers from `state_table`
        self.cur_pos: int = 0
        self._rope_pos: int = 0
        self._states: list[Any] = []
        self.reset()

    @property
    def is_multimodal(self) -> bool:
        return bool(self._modality_encoders)

    @property
    def state_contracts(self) -> dict[str, Any]:
        """Returns the model's `state_contracts` dictionary (auto-synthesized if legacy)."""
        raw = self.manifest.get("state_contracts")
        if isinstance(raw, dict) and "states" in raw:
            return raw
        states_out: list[dict[str, Any]] = []
        all_trunc = True
        for idx, entry in enumerate(self.manifest.get("state_table", [])):
            kind = entry["kind"]
            windowed = kind == "kv_cache" and (
                entry.get("mode") == "sliding_window" or entry.get("window_size") is not None
            )
            trunc = kind == "kv_cache" and not windowed
            all_trunc = all_trunc and trunc
            states_out.append(
                {
                    **entry,
                    "state_id": f"state_{idx}",
                    "representation": (
                        "kv_prefix"
                        if trunc
                        else ("kv_ring_window" if windowed else ("conv_ring_window" if kind == "conv_state" else "recurrent"))
                    ),
                    "recoverability": "any_prefix" if trunc else "snapshot_only",
                    "infergen_recoverability": "truncatable" if trunc else "length_bound",
                    "truncatable": trunc,
                    "truncate": "slice_prefix" if trunc else "reject",
                    "eviction_policy": (
                        "none"
                        if trunc
                        else ("sliding_window_ring" if windowed else ("conv_shift_ring" if kind == "conv_state" else "in_place_overwrite"))
                    ),
                }
            )
        return {
            "joint_recoverability": "any_prefix" if all_trunc else "snapshot_only",
            "infergen_recoverability": "truncatable" if all_trunc else "length_bound",
            "truncatable": all_trunc,
            "states": states_out,
        }

    @property
    def is_truncatable(self) -> bool:
        return bool(self.state_contracts.get("truncatable", False))

    def reset(self) -> None:
        """Resets sequence cursor and allocates clean device-resident state buffers."""
        import iree.runtime as ireert

        self.cur_pos = 0
        self._rope_pos = 0
        self._states = []
        dev = self._config.device
        for entry in self.manifest["state_table"]:
            kind = entry["kind"]
            np_dt = _mlir_dtype_to_np(entry["dtype"])
            if kind == "kv_cache":
                heads = int(entry["heads"])
                head_dim = int(entry["head_dim"])
                win = entry.get("window_size")
                is_ring = entry.get("mode") == "sliding_window" and win is not None
                cap = min(self.max_cache_len, int(win)) if is_ring else self.max_cache_len
                zeros = np.zeros((2, 1, heads, cap, head_dim), dtype=np_dt)
            elif kind == "conv_state":
                channels = int(entry["channels"])
                kernel_size = int(entry["kernel_size"])
                zeros = np.zeros((1, channels, kernel_size - 1), dtype=np_dt)
            elif kind == "recurrent_state":
                shape = tuple(int(d) for d in entry["shape"])
                zeros = np.zeros((1, *shape), dtype=np_dt)
            else:
                raise NotImplementedError(
                    f"Tier 1 IREE runtime does not support state kind {kind!r}"
                )
            self._states.append(ireert.asdevicearray(dev, zeros))

    def snapshot(self) -> dict[str, Any]:
        """Captures an immutable host-backed state checkpoint for COW prefix branching."""
        return {
            "cur_pos": int(self.cur_pos),
            "rope_pos": int(self._rope_pos),
            "buffers": [np.asarray(s.to_host()).copy() for s in self._states],
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restores a previously captured `snapshot()` across all heterogeneous states."""
        import iree.runtime as ireert

        bufs = snapshot["buffers"]
        if len(bufs) != len(self._states):
            raise ValueError(
                f"Snapshot buffer count ({len(bufs)}) does not match model states ({len(self._states)})."
            )
        dev = self._config.device
        self._states = [ireert.asdevicearray(dev, b.copy()) for b in bufs]
        self.cur_pos = int(snapshot["cur_pos"])
        self._rope_pos = int(snapshot["rope_pos"])

    def truncate(self, target_pos: int) -> None:
        """Rolls back sequence cursor in O(1) if `truncatable`, else rejects fail-closed."""
        if target_pos < 0 or target_pos > self.cur_pos:
            raise ValueError(
                f"Invalid truncate target_pos={target_pos} for current cur_pos={self.cur_pos}."
            )
        if target_pos == self.cur_pos:
            return
        contracts = self.state_contracts
        non_trunc = [
            f"{s.get('state_id', idx)}({s.get('kind')}:{s.get('eviction_policy', 'length_bound')})"
            for idx, s in enumerate(contracts.get("states", []))
            if not s.get("truncatable", s.get("recoverability") == "any_prefix")
        ]
        if non_trunc:
            raise ValueError(
                "Backward prefix truncation rejected: model contains length_bound states "
                f"that overwrite or evict history [{', '.join(non_trunc)}]; use snapshot()/restore()."
            )
        delta = self.cur_pos - target_pos
        self.cur_pos = int(target_pos)
        self._rope_pos = max(0, self._rope_pos - delta)

    def retention_report(self) -> dict[str, Any]:
        """Computes InferGen-style per-state resident byte accounting at `cur_pos`."""
        contracts = self.state_contracts
        items: list[dict[str, Any]] = []
        kv_bytes = 0
        rec_bytes = 0
        all_bounded = True
        for idx, (st_arr, c_meta) in enumerate(
            zip(self._states, contracts.get("states", []))
        ):
            host_view = np.asarray(st_arr.to_host())
            elem_sz = int(host_view.dtype.itemsize)
            kind = c_meta.get("kind")
            trunc = bool(c_meta.get("truncatable", c_meta.get("recoverability") == "any_prefix"))
            if kind == "kv_cache":
                cap = int(host_view.shape[3])
                active_rows = min(self.cur_pos, cap)
                logical_bytes = int(2 * host_view.shape[2] * active_rows * host_view.shape[4] * elem_sz)
                bounded = not trunc
                kv_bytes += logical_bytes
            else:
                logical_bytes = int(host_view.nbytes)
                bounded = True
                rec_bytes += logical_bytes
            all_bounded = all_bounded and bounded
            items.append(
                {
                    "state_id": c_meta.get("state_id", f"state_{idx}"),
                    "kind": kind,
                    "representation": c_meta.get("representation"),
                    "truncatable": trunc,
                    "eviction_policy": c_meta.get("eviction_policy"),
                    "allocated_bytes": int(host_view.nbytes),
                    "active_retained_bytes": logical_bytes,
                    "bounded": bounded,
                }
            )
        return {
            "committed_tokens": int(self.cur_pos),
            "recoverability": contracts.get("infergen_recoverability"),
            "truncatable": bool(contracts.get("truncatable", False)),
            "bounded_state": all_bounded,
            "retained_state_bytes": kv_bytes + rec_bytes,
            "retained_kv_bytes": kv_bytes,
            "retained_recurrent_bytes": rec_bytes,
            "items": items,
        }

    @staticmethod
    def _logits_to_f32(dev_array: Any) -> np.ndarray:
        host = np.asarray(dev_array.to_host())
        return host.astype(np.float32)

    def encode_image(
        self,
        pixel_values: np.ndarray,
        image_grid_thw: np.ndarray,
    ) -> Any:
        """Executes the manifest's `image` modality_encoder (and optional projector)."""
        if "image" not in self._modality_encoders:
            raise RuntimeError("This model does not declare an image modality_encoder stage.")
        enc_meta, enc_fn = self._modality_encoders["image"]
        inputs_meta = enc_meta.get("inputs", [])
        pv_dt = _parse_vtensor_spec(inputs_meta[0]["type"])[1] if inputs_meta else "bf16"
        pv_arr = np.asarray(pixel_values, dtype=_mlir_dtype_to_np(pv_dt))
        grid_arr = np.asarray(image_grid_thw, dtype=np.int64)
        vis_embeds = enc_fn(pv_arr, grid_arr)
        if self._projector_stage is not None:
            _, proj_fn = self._projector_stage
            vis_embeds = proj_fn(vis_embeds)
        return vis_embeds

    def _run_lm_head(self, hidden_dev: Any, seq_len: int) -> np.ndarray:
        assert self._lm_head_fn is not None
        hidden_host = np.asarray(hidden_dev.to_host())
        hidden_2d = hidden_host.reshape(seq_len, hidden_host.shape[-1])
        cu_seqlens = np.array([0, seq_len], dtype=np.int32)
        logits_dev = self._lm_head_fn(hidden_2d, cu_seqlens)
        logits = self._logits_to_f32(logits_dev)
        if logits.ndim == 2:
            logits = logits[None, :, :]
        return logits

    def prefill(
        self,
        input_ids: np.ndarray | list[int],
        position_ids: np.ndarray | None = None,
        *,
        pixel_values: np.ndarray | None = None,
        image_grid_thw: np.ndarray | None = None,
        image_token_id: int | None = None,
    ) -> np.ndarray:
        """Executes the full prefill pipeline and returns float32 logits `[1, ?, vocab]`."""
        import iree.runtime as ireert

        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        seq_len = int(ids.shape[1])
        img_tok_id = image_token_id if image_token_id is not None else self.image_token_id
        grid_merge = 2
        if "image" in self._modality_encoders:
            grid_merge = int(self._modality_encoders["image"][0].get("grid_merge_factor", 2))

        if position_ids is None:
            if self._prefill_pos_rows > 1:
                pos, next_rope = _build_mrope_position_ids(
                    ids,
                    pos_rows=self._prefill_pos_rows,
                    start_seq_pos=self.cur_pos,
                    start_rope_pos=self._rope_pos,
                    image_grid_thw=image_grid_thw,
                    image_token_id=img_tok_id,
                    grid_merge_factor=grid_merge,
                )
            else:
                pos = np.arange(
                    self.cur_pos, self.cur_pos + seq_len, dtype=np.int64
                )[None, :]
                next_rope = self._rope_pos + seq_len
        else:
            pos = np.asarray(position_ids, dtype=np.int64)
            next_rope = int(np.max(pos[-1])) + 1 if pos.ndim == 3 else (self._rope_pos + seq_len)

        if self._prefill_expects_embeds:
            if self._embed_fn is None:
                raise RuntimeError(
                    "Prefill stage expects `hidden_states` embeddings, but `@__embed_tokens` "
                    "was not found in the compiled VMFB. Re-compile with `mlir-llm-compile-iree`."
                )
            embeds_dev = self._embed_fn(ids)
            if pixel_values is not None:
                if image_grid_thw is None:
                    raise ValueError("`image_grid_thw` is required when `pixel_values` is provided.")
                if img_tok_id is None:
                    raise ValueError("`image_token_id` could not be inferred; please pass it explicitly.")
                vis_dev = self.encode_image(pixel_values, image_grid_thw)
                embeds_np = np.asarray(embeds_dev.to_host()).copy()
                vis_np = np.asarray(vis_dev.to_host())
                mask = ids[0] == int(img_tok_id)
                n_slots = int(mask.sum())
                if n_slots != int(vis_np.shape[0]):
                    raise ValueError(
                        f"Image token placeholder count ({n_slots}) does not match "
                        f"image_encoder output tokens ({vis_np.shape[0]})."
                    )
                embeds_np[0, mask] = vis_np.astype(embeds_np.dtype)
                prefill_in = ireert.asdevicearray(self._config.device, embeds_np)
            else:
                prefill_in = embeds_dev
        else:
            prefill_in = ids

        outputs = self._prefill_fn(prefill_in, pos, int(self.cur_pos), *self._states)
        primary_dev = outputs[0]
        self._states = list(outputs[1:])
        self.cur_pos += seq_len
        self._rope_pos = next_rope

        if self._prefill_outputs_hidden and self._lm_head_fn is not None:
            return self._run_lm_head(primary_dev, seq_len)
        return self._logits_to_f32(primary_dev)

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
        step_len = int(ids.shape[1])

        if self._decode_pos_rows > 1:
            seq_start = self.cur_pos if position_id is None else int(position_id)
            rope_start = self._rope_pos if position_id is None else int(position_id)
            rope_1d = np.arange(rope_start, rope_start + step_len, dtype=np.int64)
            if self._decode_pos_rows == 4:
                text_1d = np.arange(seq_start, seq_start + step_len, dtype=np.int64)
                pos = np.stack([text_1d, rope_1d, rope_1d, rope_1d], axis=0)[:, None, :]
            else:
                pos = np.broadcast_to(
                    rope_1d[None, None, :], (self._decode_pos_rows, 1, step_len)
                ).copy()
        else:
            pos_val = self.cur_pos if position_id is None else int(position_id)
            pos = np.arange(pos_val, pos_val + step_len, dtype=np.int64)[None, :]

        outputs = self._decode_fn(ids, pos, int(self.cur_pos), *self._states)
        primary_dev = outputs[0]
        self._states = list(outputs[1:])
        self.cur_pos += step_len
        self._rope_pos += step_len

        if self._decode_outputs_hidden and self._lm_head_fn is not None:
            return self._run_lm_head(primary_dev, step_len)
        return self._logits_to_f32(primary_dev)

    def generate_greedy(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 16,
        eos_token_id: int | None = None,
        pixel_values: np.ndarray | None = None,
        image_grid_thw: np.ndarray | None = None,
        image_token_id: int | None = None,
    ) -> list[int]:
        """Runs full prefill + autoregressive greedy decoding and returns generated token IDs."""
        self.reset()
        logits = self.prefill(
            prompt_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_token_id=image_token_id,
        )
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
