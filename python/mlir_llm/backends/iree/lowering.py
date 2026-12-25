"""Lowers nested `llm` + `torch` Dialect MLIR into IREE Input MLIR & compiles `.vmfb`.

Implements the decoupled production lowering strategy:
  1. `llm.weight_ref` -> `util.global = #flow.parameter.named<"model"::"<key>">` +
     `util.global.load` (zero-copy direct `.safetensors` mmap; auto-resolves `tied_to`
     aliases and inlines tiny non-persistent `computed_buffer`s like `inv_freq`).
  2. `llm.model` + `llm.stage` -> single `builtin.module` with multiple public
     `func.func` entry points (`@prefill`, `@decode`) sharing global weights.
  3. `!llm.kv_cache` + `llm.state_update` -> Tier 1 pre-allocated KV tensor
     `tensor<2x1xH_kvxMaxSeqxDxT>` updated via `tensor.insert_slice` at `%start_pos`.
  4. `llm.attention` -> 5D zero-copy GQA `iree_linalg_ext.attention` (eliminating
     `repeat_kv` copies and enabling IREE's cross-backend FlashAttention codegen on
     CPU, CUDA, ROCm, Vulkan, and Metal).
  5. `#llm.profile` bounds -> `util.assume.int` dynamic dimension range hints.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IREELoweringOptions:
    """Configuration for lowering `llm` + `torch` MLIR to IREE and compiling `.vmfb`."""

    max_cache_len: int = 512
    parameter_scope: str = "model"
    target_backend: str = "llvm-cpu"  # "llvm-cpu" | "cuda" | "rocm" | "vulkan-spirv" | "metal-spirv"
    target_cpu: str = "host"
    target_chip: str = ""  # e.g. "sm_80"/"sm_89"/"sm_120" for cuda, "gfx942" for rocm, "rdna3"/"ampere" for vulkan-spirv
    opt_level: str = "O3"  # "", "O0", "O1", "O2", "O3"
    specialize_decode_seq_len_one: bool = True
    tie_inplace_state_buffers: bool = True
    enable_horizontal_contraction_fusion: bool = True
    enable_cpu_ukernels: bool = True
    last_token_logits_only: bool = False
    tuning_spec_path: str = ""
    enable_default_tuning_specs: bool = False
    prefetch_num_stages: int | None = None
    enable_shared_memory_reuse: bool = False
    extra_compile_args: tuple[str, ...] = ()


_VTENSOR_RE = re.compile(r"^!torch\.vtensor<\[([^\]]*)\],([^>]+)>$")
_KV_CACHE_RE = re.compile(
    r"^!llm\.kv_cache<mode\s*=\s*(\w+),\s*heads\s*=\s*(\d+),\s*head_dim\s*=\s*(\d+),\s*dtype\s*=\s*(\w+)(?:,\s*window_size\s*=\s*(\d+))?.*>$"
)
_CONV_STATE_RE = re.compile(
    r"^!llm\.conv_state<kernel_size\s*=\s*(\d+),\s*channels\s*=\s*(\d+),\s*dtype\s*=\s*(\w+).*>$"
)
_RECURRENT_STATE_RE = re.compile(
    r"^!llm\.recurrent_state<mode\s*=\s*(\w+),\s*shape\s*=\s*\[([^\]]+)\],\s*dtype\s*=\s*(\w+).*>$"
)
_WEIGHT_TYPE_RE = re.compile(r"^!llm\.weight<\[([^\]]*)\],\s*([^>]+)>$")

_STAGE_START_RE = re.compile(
    r"^\s*llm\.stage\s+@(\w+)\s+role\s*=\s*#llm\.role<(\w+)>\s*\(\s*$"
)
_WEIGHT_REF_RE = re.compile(
    r'^\s*(%[\w$.-]+)\s*=\s*llm\.weight_ref\s+"([^"]+)"\s*:\s*(!llm\.weight<[^>]+>)\s*$'
)
_CAST_WEIGHT_RE = re.compile(
    r"^\s*(%[\w$.-]+)\s*=\s*builtin\.unrealized_conversion_cast\s+(%[\w$.-]+)\s*:\s*(!llm\.weight<[^>]+>)\s+to\s+(!torch\.vtensor<[^>]+>)\s*$"
)
_EMBEDDING_RE = re.compile(
    r"^\s*(%[\w$.-]+)\s*=\s*llm\.embedding\s+(%[\w$.-]+),\s*(%[\w$.-]+)\s*:\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.weight<[^>]+>)\)\s*->\s*(!torch\.vtensor<[^>]+>)\s*$"
)
_LAYER_START_RE = re.compile(
    r"^\s*(?:(.+?)\s*=\s*)?llm\.layer\s*\(([^)]*)\)\s*<\{([^}]*)\}>\s*:\s*\((.+)\)\s*->\s*\((.+)\)\s*\{\s*$"
)
_YIELD_RE = re.compile(r"^\s*llm\.yield\s+(.+?)\s*:\s*(.+)$")
_STATE_UPDATE_RE = re.compile(
    r"^\s*(%[\w$.-]+)\s*=\s*llm\.state_update\s+(%[\w$.-]+),\s*(%[\w$.-]+),\s*(%[\w$.-]+),\s*(%[\w$.-]+)\s*:\s*\((!llm\.kv_cache<[^>]+>),\s*(!torch\.vtensor<[^>]+>),\s*(!torch\.vtensor<[^>]+>),\s*(!torch\.vtensor<[^>]+>)\)\s*->\s*(!llm\.kv_cache<[^>]+>)\s*$"
)
_ATTENTION_RE = re.compile(
    r"^\s*(%[\w$.-]+)\s*=\s*llm\.attention\s+(%[\w$.-]+),\s*(%[\w$.-]+),\s*(%[\w$.-]+)\s*<\{([^}]*)\}>\s*:\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.kv_cache<[^>]+>),\s*(!torch\.vtensor<[^>]+>)\)\s*->\s*(!torch\.vtensor<[^>]+>)\s*$"
)
_CAUSAL_CONV1D_RE = re.compile(
    r"^\s*(%[\w$.-]+),\s*(%[\w$.-]+)\s*=\s*llm\.causal_conv1d\s+(%[\w$.-]+),\s*(%[\w$.-]+)\s+weight\s*=\s*(%[\w$.-]+)\s*:\s*(!torch\.vtensor<[^>]+>),\s*(%[\w$.-]+)\s*:\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.conv_state<[^>]+>),\s*(!torch\.vtensor<[^>]+>)\)\s*->\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.conv_state<[^>]+>)\)\s*$"
)
_GDN_OP_RE = re.compile(
    r"^\s*(%[\w$.-]+),\s*(%[\w$.-]+)\s*=\s*llm\.(gdn_chunk|gdn_recurrent)\s*\(([^)]+)\),\s*(%[\w$.-]+),\s*(%[\w$.-]+)(?:\s*<\{([^}]*)\}>)?\s*:\s*\((.+)\)\s*->\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.recurrent_state<[^>]+>)\)\s*$"
)
_RECURRENT_SCAN_RE = re.compile(
    r"^\s*(%[\w$.-]+),\s*(%[\w$.-]+)\s*=\s*llm\.recurrent_scan\s*\(([^)]+)\)\s*init\((%[\w$.-]+)\)(?:,\s*(%[\w$.-]+))?(?:\s*<\{([^}]*)\}>)?\s*:\s*\((.+)\)\s*->\s*\((!torch\.vtensor<[^>]+>),\s*(!llm\.recurrent_state<[^>]+>)\)\s*(\{)?\s*$"
)
_BB0_ARGS_RE = re.compile(r"^\s*\^bb0\((.+)\):\s*$")
_TOKEN_SELECT_RE = re.compile(
    r"^\s*(%[\w$.-]+)\s*=\s*llm\.token_select\s+(%[\w$.-]+),\s*(%[\w$.-]+)\s*(?:<\{([^}]*)\}>|\{([^}]*)\})?\s*:\s*\((!torch\.vtensor<[^>]+>),\s*(!torch\.vtensor<[^>]+>)\)\s*->\s*(!torch\.vtensor<[^>]+>)\s*$"
)
_RETURN_RE = re.compile(r"^\s*llm\.return\s+(.+?)\s*:\s*(.+)$")


def _vtensor_to_builtin(vty: str) -> tuple[str, list[str], str]:
    """Converts `!torch.vtensor<[1,?,896],bf16>` -> `('tensor<1x?x896xbf16>', ['1','?','896'], 'bf16')`."""
    m = _VTENSOR_RE.match(vty.strip())
    if not m:
        raise ValueError(f"Unsupported torch vtensor type: {vty!r}")
    dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
    raw_dt = m.group(2).strip()
    builtin_dt = {"si64": "i64", "si32": "i32", "si16": "i16", "si8": "i8", "ui8": "i8"}.get(
        raw_dt, raw_dt
    )
    dim_prefix = "x".join(dims) + "x" if dims else ""
    return f"tensor<{dim_prefix}{builtin_dt}>", dims, builtin_dt


def _weight_to_builtin(wty: str) -> str:
    m = _WEIGHT_TYPE_RE.match(wty.strip())
    if not m:
        raise ValueError(f"Unsupported llm.weight type: {wty!r}")
    dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
    raw_dt = m.group(2).strip()
    builtin_dt = {"si64": "i64", "si32": "i32"}.get(raw_dt, raw_dt)
    dim_prefix = "x".join(dims) + "x" if dims else ""
    return f"tensor<{dim_prefix}{builtin_dt}>"


def _kv_cache_to_builtin(
    kv_ty: str, max_cache_len: int
) -> tuple[str, int, int, str, int | None, int, bool]:
    m = _KV_CACHE_RE.match(kv_ty.strip())
    if not m:
        raise ValueError(f"Unsupported !llm.kv_cache type for Tier 1 IREE lowering: {kv_ty!r}")
    mode, heads_s, dim_s, dtype, win_s = m.groups()
    heads = int(heads_s)
    head_dim = int(dim_s)
    window = int(win_s) if win_s is not None else None
    is_ring = mode == "sliding_window" and window is not None
    cap = min(max_cache_len, window) if is_ring and window is not None else max_cache_len
    return (
        f"tensor<2x1x{heads}x{cap}x{head_dim}x{dtype}>",
        heads,
        head_dim,
        dtype,
        window,
        cap,
        is_ring,
    )


_VTENSOR_ANY_RE = re.compile(r"!torch\.vtensor<\[([^\]]*)\],([^>]+)>")


def _specialize_vtensor_seq1(text: str) -> str:
    """Specializes dynamic sequence `?` dims inside `!torch.vtensor<...>` to static `1`."""

    def _sub(m: re.Match[str]) -> str:
        dims = [
            ("1" if d.strip() == "?" else d.strip())
            for d in m.group(1).split(",")
            if d.strip()
        ]
        return f"!torch.vtensor<[{','.join(dims)}],{m.group(2)}>"

    return _VTENSOR_ANY_RE.sub(_sub, text)


def _replace_vtensor_dyn(vty: str, dyn_val: str) -> str:
    m = _VTENSOR_RE.match(vty.strip())
    if not m:
        return vty
    dims = [
        (dyn_val if d.strip() == "?" else d.strip())
        for d in m.group(1).split(",")
        if d.strip()
    ]
    return f"!torch.vtensor<[{','.join(dims)}],{m.group(2).strip()}>"


_TORCH_OP_RE = re.compile(
    r'^(\s*)(%[\w$.-]+(?::\d+|(?:\s*,\s*%[\w$.-]+)*))\s*=\s*"(torch\.[^"]+)"\(([^)]*)\)(\s*<\{.*?\}>)?\s*:\s*\((.*)\)\s*->\s*(.+)\s*$'
)


def _specialize_decode_stage_seq1(
    raw_arg_lines: list[str],
    raw_res_lines: list[str],
    body_lines: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Shape-propagating M=1 specialization for `@decode` stages.

    Replaces genuine sequence `?` dims with `1` at stage boundaries while computing exact
    flattened dimensions across `reshape`/`view`/`flatten` (e.g., `[1,1,16,128]` ->
    `[?,128]` becomes `[16,128]`) and propagating them to downstream ops.
    """
    ssa_vtype: dict[str, str] = {}
    ssa_list_dyn: dict[str, set[str]] = {}
    layer_res_stack: list[list[str]] = []

    spec_arg_lines: list[str] = []
    for al in raw_arg_lines:
        if "batch_offset" in al or "slot_mapping" in al:
            spec_arg_lines.append(al)
            continue
        sp_al = _specialize_vtensor_seq1(al)
        spec_arg_lines.append(sp_al)
        decl_part = sp_al.split("{", 1)[0]
        if ":" in decl_part:
            ssa_name, ty_str = [x.strip() for x in decl_part.split(":", 1)]
            if ty_str.startswith("!torch.vtensor<"):
                ssa_vtype[ssa_name] = ty_str

    spec_res_lines = [_specialize_vtensor_seq1(rl) for rl in raw_res_lines]
    spec_body_lines: list[str] = []

    def _parse_dims(vty: str) -> tuple[list[str], str] | None:
        m = _VTENSOR_RE.match(vty.strip())
        if not m:
            return None
        dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
        return dims, m.group(2).strip()

    def _record_lhs(lhs_str: str, out_tys: list[str], list_dyn: set[str]) -> None:
        lhs_clean = lhs_str.strip()
        if ":" in lhs_clean and "," not in lhs_clean:
            base, cnt_s = lhs_clean.split(":", 1)
            for idx in range(int(cnt_s)):
                if idx < len(out_tys) and out_tys[idx].startswith("!torch.vtensor<"):
                    ssa_vtype[f"{base}#{idx}"] = out_tys[idx]
            return
        lhs_ssas = [x.strip() for x in lhs_clean.split(",") if x.strip()]
        for ssa, ty in zip(lhs_ssas, out_tys):
            if ty.startswith("!torch.vtensor<"):
                ssa_vtype[ssa] = ty
            elif ty == "!torch.list<vtensor>" and list_dyn:
                ssa_list_dyn[ssa] = set(list_dyn)

    for line in body_lines:
        # 1. llm.layer header
        lm = _LAYER_START_RE.match(line)
        if lm:
            lhs_str = lm.group(1) or ""
            res_ssas = [x.strip() for x in lhs_str.split(",") if x.strip()]
            layer_res_stack.append(res_ssas)
            spec_body_lines.append(_specialize_vtensor_seq1(line))
            continue

        # 2. llm.yield inside llm.layer -> bind layer results to exact yielded types
        ym = _YIELD_RE.match(line)
        if ym and layer_res_stack:
            y_vals = [x.strip() for x in ym.group(1).split(",")]
            y_tys = _split_top_level_types(ym.group(2))
            res_ssas = layer_res_stack.pop()
            new_y_tys: list[str] = []
            for yv, yt in zip(y_vals, y_tys):
                if yt.startswith("!torch.vtensor<"):
                    sp_t = ssa_vtype.get(yv, _specialize_vtensor_seq1(yt))
                    new_y_tys.append(sp_t)
                else:
                    new_y_tys.append(yt)
            for r_ssa, sp_t in zip(res_ssas, new_y_tys):
                if sp_t.startswith("!torch.vtensor<"):
                    ssa_vtype[r_ssa] = sp_t
            indent = line[: len(line) - len(line.lstrip())]
            spec_body_lines.append(
                f"{indent}llm.yield {', '.join(y_vals)} : {', '.join(new_y_tys)}"
            )
            continue

        # 3. builtin.unrealized_conversion_cast
        cm = _CAST_WEIGHT_RE.match(line)
        if cm:
            dst_ssa, _src_w, _wty, dst_vty = cm.groups()
            ssa_vtype[dst_ssa] = dst_vty
            spec_body_lines.append(line)
            continue

        # 4. General "torch.*" op -> propagate exact operand & reshape/view shapes
        tm = _TORCH_OP_RE.match(line)
        if tm:
            indent, lhs_str, op_name, args_str, attrs_str, in_tys_str, out_tys_raw = tm.groups()
            attrs_str = attrs_str or ""
            args_list = [a.strip() for a in args_str.split(",") if a.strip()]
            in_tys = _split_top_level_types(in_tys_str) if in_tys_str.strip() else []

            out_stripped = out_tys_raw.strip()
            multi_out = out_stripped.startswith("(") and out_stripped.endswith(")")
            raw_out_tys = (
                _split_top_level_types(out_stripped[1:-1]) if multi_out else [out_stripped]
            )

            spec_in_tys: list[str] = []
            in_dyn_vals: set[str] = set()
            for arg_ssa, raw_ty in zip(args_list, in_tys):
                if raw_ty.startswith("!torch.vtensor<"):
                    sp_ty = ssa_vtype.get(arg_ssa, _specialize_vtensor_seq1(raw_ty))
                    spec_in_tys.append(sp_ty)
                    rp = _parse_dims(raw_ty)
                    sp = _parse_dims(sp_ty)
                    if rp and sp and len(rp[0]) == len(sp[0]):
                        for rd, sd in zip(rp[0], sp[0]):
                            if rd == "?":
                                in_dyn_vals.add(sd)
                else:
                    spec_in_tys.append(raw_ty)
                    if arg_ssa in ssa_list_dyn:
                        in_dyn_vals.update(ssa_list_dyn[arg_ssa])
            if len(spec_in_tys) < len(in_tys):
                spec_in_tys.extend(_specialize_vtensor_seq1(t) for t in in_tys[len(spec_in_tys) :])

            spec_out_tys: list[str] = []
            for raw_ot in raw_out_tys:
                if not raw_ot.startswith("!torch.vtensor<"):
                    spec_out_tys.append(raw_ot)
                    continue
                if (
                    op_name
                    in ("torch.aten.reshape", "torch.aten.view", "torch.aten.flatten.using_ints")
                    and spec_in_tys
                    and spec_in_tys[0].startswith("!torch.vtensor<")
                ):
                    in_p = _parse_dims(spec_in_tys[0])
                    out_p = _parse_dims(raw_ot)
                    if (
                        in_p
                        and out_p
                        and all(d.isdigit() for d in in_p[0])
                        and out_p[0].count("?") == 1
                    ):
                        numel = math.prod(int(d) for d in in_p[0])
                        known = math.prod(int(d) for d in out_p[0] if d != "?")
                        if known > 0 and numel % known == 0:
                            new_dims = [
                                str(numel // known) if d == "?" else d for d in out_p[0]
                            ]
                            spec_out_tys.append(
                                f"!torch.vtensor<[{','.join(new_dims)}],{out_p[1]}>"
                            )
                            continue
                if len(in_dyn_vals) == 1:
                    spec_out_tys.append(_replace_vtensor_dyn(raw_ot, next(iter(in_dyn_vals))))
                else:
                    spec_out_tys.append(_specialize_vtensor_seq1(raw_ot))

            _record_lhs(lhs_str, spec_out_tys, in_dyn_vals)
            out_sig = f"({', '.join(spec_out_tys)})" if multi_out else spec_out_tys[0]
            spec_body_lines.append(
                f'{indent}{lhs_str} = "{op_name}"({args_str}){attrs_str} : ({", ".join(spec_in_tys)}) -> {out_sig}'
            )
            continue

        # 5. llm.* ops / ^bb0 / other lines -> specialize `? -> 1` and record vtensor results
        sp_line = _specialize_vtensor_seq1(line)
        bb_m = _BB0_ARGS_RE.match(sp_line)
        if bb_m:
            for decl in _split_top_level_types(bb_m.group(1)):
                if ":" in decl:
                    s_name, s_ty = [x.strip() for x in decl.split(":", 1)]
                    if s_ty.startswith("!torch.vtensor<"):
                        ssa_vtype[s_name] = s_ty
        elif "=" in sp_line and "->" in sp_line:
            lhs_part, rhs_part = sp_line.split("=", 1)
            out_part = rhs_part.rsplit("->", 1)[1].strip().rstrip("{").strip()
            if out_part.startswith("(") and out_part.endswith(")"):
                out_tys_l = _split_top_level_types(out_part[1:-1])
            else:
                out_tys_l = [out_part]
            _record_lhs(lhs_part, out_tys_l, set())
        spec_body_lines.append(sp_line)

    return spec_arg_lines, spec_res_lines, spec_body_lines


def _conv_state_to_builtin(cs_ty: str) -> tuple[str, int, int, str]:
    m = _CONV_STATE_RE.match(cs_ty.strip())
    if not m:
        raise ValueError(f"Unsupported !llm.conv_state type: {cs_ty!r}")
    k_s, c_s, dt = m.groups()
    kernel = int(k_s)
    channels = int(c_s)
    return f"tensor<1x{channels}x{kernel - 1}x{dt}>", kernel, channels, dt


def _recurrent_state_to_builtin(rs_ty: str) -> tuple[str, str, tuple[int, ...], str]:
    m = _RECURRENT_STATE_RE.match(rs_ty.strip())
    if not m:
        raise ValueError(f"Unsupported !llm.recurrent_state type: {rs_ty!r}")
    mode, shape_s, dt = m.groups()
    dims = tuple(int(d.strip()) for d in shape_s.split(",") if d.strip())
    dim_str = "x".join(str(d) for d in dims)
    return f"tensor<1x{dim_str}x{dt}>", mode, dims, dt


def _split_top_level_types(text: str) -> list[str]:
    parts: list[str] = []
    depth_a = depth_s = depth_p = 0
    buf: list[str] = []
    for ch in text:
        if ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a -= 1
        elif ch == "[":
            depth_s += 1
        elif ch == "]":
            depth_s -= 1
        elif ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        if ch == "," and depth_a == 0 and depth_s == 0 and depth_p == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _build_gdn_helper_mlir(
    fn_name: str,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    in_dt: str,
    use_l2norm: bool,
    eps: float,
) -> str:
    """Emits a private pure-Linalg + `scf.for` Gated Delta Rule helper function.

    Computes exact float32 Gated Delta Rule recurrence across dynamic sequence length:
      - Optional L2 normalization on Q/K (`x * rsqrt(sum(x^2) + eps)`) and `q *= dk**-0.5`
      - Optional GVA head repeat when `hk != hv`
      - Static-inner-shape `scf.for %t = 0 to %seq` with fused `linalg.generic` ops:
          S_dec   = S * exp(g_t)
          kv_mem  = sum_k(S_dec * k_t)
          delta   = (v_t - kv_mem) * beta_t
          S_next  = S_dec + k_t * delta
          y_t     = sum_k(S_next * q_t)
    """
    q_in_ty = f"tensor<1x?x{hk}x{dk}x{in_dt}>"
    k_in_ty = f"tensor<1x?x{hk}x{dk}x{in_dt}>"
    v_in_ty = f"tensor<1x?x{hv}x{dv}x{in_dt}>"
    g_in_ty = f"tensor<1x?x{hv}xf32>"
    b_in_ty = f"tensor<1x?x{hv}x{in_dt}>"
    st_ty = f"tensor<1x{hv}x{dk}x{dv}xf32>"
    out_ty = f"tensor<1x?x{hv}x{dv}x{in_dt}>"

    q_f32_ty = f"tensor<1x?x{hv}x{dk}xf32>"
    v_f32_ty = f"tensor<1x?x{hv}x{dv}xf32>"
    b_f32_ty = f"tensor<1x?x{hv}xf32>"
    scale_val = dk ** -0.5

    lines = [
        f"  func.func private @{fn_name}(%q_in: {q_in_ty}, %k_in: {k_in_ty}, %v_in: {v_in_ty}, %g_in: {g_in_ty}, %b_in: {b_in_ty}, %st_in: {st_ty}) -> ({out_ty}, {st_ty}) {{",
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        "    %zero = arith.constant 0.000000e+00 : f32",
        f"    %scale = arith.constant {scale_val:.9e} : f32",
        f"    %eps = arith.constant {eps:.9e} : f32",
        f"    %seq = tensor.dim %q_in, %c1 : {q_in_ty}",
    ]

    # Helper to promote 4D [1, ?, H, D] to f32 (handling optional GVA head repeat hk -> hv)
    def _emit_cast_4d(src: str, src_ty: str, dst: str, dst_h: int, src_h: int, dim: int) -> None:
        dst_ty = f"tensor<1x?x{dst_h}x{dim}xf32>"
        if src_h == dst_h and in_dt == "f32":
            lines.append(f"    {dst} = tensor.cast {src} : {src_ty} to {dst_ty}")
            return
        if src_h == dst_h:
            lines.extend(
                [
                    f"    {dst}_e = tensor.empty(%seq) : {dst_ty}",
                    f"    {dst} = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, s, h, d) -> (b, s, h, d)>, affine_map<(b, s, h, d) -> (b, s, h, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                    f"    }} ins({src} : {src_ty}) outs({dst}_e : {dst_ty}) {{",
                    f"    ^bb0(%x: {in_dt}, %o: f32):",
                    f"      %xf = arith.extf %x : {in_dt} to f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {dst_ty}",
                ]
            )
        else:
            rep = dst_h // src_h
            exp_ty = f"tensor<1x?x{src_h}x{rep}x{dim}xf32>"
            lines.extend(
                [
                    f"    {dst}_e5 = tensor.empty(%seq) : {exp_ty}",
                    f"    {dst}_5 = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, s, h, r, d) -> (b, s, h, d)>, affine_map<(b, s, h, r, d) -> (b, s, h, r, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]',
                    f"    }} ins({src} : {src_ty}) outs({dst}_e5 : {exp_ty}) {{",
                    f"    ^bb0(%x: {in_dt}, %o: f32):",
                    f"      %xf = arith.extf %x : {in_dt} to f32" if in_dt != "f32" else "      %xf = arith.addf %x, %zero : f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {exp_ty}",
                    f"    {dst} = tensor.collapse_shape {dst}_5 [[0], [1], [2, 3], [4]] : {exp_ty} into {dst_ty}",
                ]
            )

    _emit_cast_4d("%q_in", q_in_ty, "%q_raw", hv, hk, dk)
    _emit_cast_4d("%k_in", k_in_ty, "%k_raw", hv, hk, dk)
    _emit_cast_4d("%v_in", v_in_ty, "%v_f32", hv, hv, dv)

    # Promote beta [1, ?, hv] to f32
    if in_dt == "f32":
        lines.append(f"    %b_f32 = tensor.cast %b_in : {b_in_ty} to {b_f32_ty}")
    else:
        lines.extend(
            [
                f"    %b_e = tensor.empty(%seq) : {b_f32_ty}",
                "    %b_f32 = linalg.generic {",
                "      indexing_maps = [affine_map<(b, s, h) -> (b, s, h)>, affine_map<(b, s, h) -> (b, s, h)>],",
                '      iterator_types = ["parallel", "parallel", "parallel"]',
                f"    }} ins(%b_in : {b_in_ty}) outs(%b_e : {b_f32_ty}) {{",
                f"    ^bb0(%x: {in_dt}, %o: f32):",
                f"      %xf = arith.extf %x : {in_dt} to f32",
                "      linalg.yield %xf : f32",
                f"    }} -> {b_f32_ty}",
            ]
        )

    # Optional L2 normalization + query scaling
    if use_l2norm:
        red_ty = f"tensor<1x?x{hv}xf32>"
        for prefix, src, apply_scale in (("%q", "%q_raw", True), ("%k", "%k_raw", False)):
            lines.extend(
                [
                    f"    {prefix}_red_e = tensor.empty(%seq) : {red_ty}",
                    f"    {prefix}_red_0 = linalg.fill ins(%zero : f32) outs({prefix}_red_e : {red_ty}) -> {red_ty}",
                    f"    {prefix}_sq = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, s, h, d) -> (b, s, h, d)>, affine_map<(b, s, h, d) -> (b, s, h)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "reduction"]',
                    f"    }} ins({src} : {q_f32_ty}) outs({prefix}_red_0 : {red_ty}) {{",
                    "    ^bb0(%x: f32, %acc: f32):",
                    "      %sq = arith.mulf %x, %x : f32",
                    "      %s = arith.addf %acc, %sq : f32",
                    "      linalg.yield %s : f32",
                    f"    }} -> {red_ty}",
                    f"    {prefix}_norm_e = tensor.empty(%seq) : {q_f32_ty}",
                    f"    {prefix}_f32 = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, s, h, d) -> (b, s, h, d)>, affine_map<(b, s, h, d) -> (b, s, h)>, affine_map<(b, s, h, d) -> (b, s, h, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                    f"    }} ins({src}, {prefix}_sq : {q_f32_ty}, {red_ty}) outs({prefix}_norm_e : {q_f32_ty}) {{",
                    "    ^bb0(%x: f32, %sq: f32, %o: f32):",
                    "      %se = arith.addf %sq, %eps : f32",
                    "      %inv = math.rsqrt %se : f32",
                    "      %xn = arith.mulf %x, %inv : f32",
                    "      %xf = arith.mulf %xn, %scale : f32" if apply_scale else "      %xf = arith.addf %xn, %zero : f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {q_f32_ty}",
                ]
            )
    else:
        lines.extend(
            [
                f"    %q_sc_e = tensor.empty(%seq) : {q_f32_ty}",
                "    %q_f32 = linalg.generic {",
                "      indexing_maps = [affine_map<(b, s, h, d) -> (b, s, h, d)>, affine_map<(b, s, h, d) -> (b, s, h, d)>],",
                '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                f"    }} ins(%q_raw : {q_f32_ty}) outs(%q_sc_e : {q_f32_ty}) {{",
                "    ^bb0(%x: f32, %o: f32):",
                "      %xf = arith.mulf %x, %scale : f32",
                "      linalg.yield %xf : f32",
                f"    }} -> {q_f32_ty}",
                f"    %k_f32 = tensor.cast %k_raw : {q_f32_ty} to {q_f32_ty}",
            ]
        )

    # Recurrent scan loop over dynamic `%seq` with static inner shapes!
    qk_step_ty = f"tensor<1x{hv}x{dk}xf32>"
    v_step_ty = f"tensor<1x{hv}x{dv}xf32>"
    gb_step_ty = f"tensor<1x{hv}xf32>"
    lines.extend(
        [
            f"    %out_init = tensor.empty(%seq) : {v_f32_ty}",
            f"    %st_final, %out_f32 = scf.for %t = %c0 to %seq step %c1 iter_args(%st = %st_in, %acc = %out_init) -> ({st_ty}, {v_f32_ty}) {{",
            f"      %qt = tensor.extract_slice %q_f32[0, %t, 0, 0] [1, 1, {hv}, {dk}] [1, 1, 1, 1] : {q_f32_ty} to {qk_step_ty}",
            f"      %kt = tensor.extract_slice %k_f32[0, %t, 0, 0] [1, 1, {hv}, {dk}] [1, 1, 1, 1] : {q_f32_ty} to {qk_step_ty}",
            f"      %vt = tensor.extract_slice %v_f32[0, %t, 0, 0] [1, 1, {hv}, {dv}] [1, 1, 1, 1] : {v_f32_ty} to {v_step_ty}",
            f"      %gt = tensor.extract_slice %g_in[0, %t, 0] [1, 1, {hv}] [1, 1, 1] : {g_in_ty} to {gb_step_ty}",
            f"      %bt = tensor.extract_slice %b_f32[0, %t, 0] [1, 1, {hv}] [1, 1, 1] : {b_f32_ty} to {gb_step_ty}",
            f"      %eg_e = tensor.empty() : {gb_step_ty}",
            "      %eg = linalg.generic {",
            "        indexing_maps = [affine_map<(b, h) -> (b, h)>, affine_map<(b, h) -> (b, h)>],",
            '        iterator_types = ["parallel", "parallel"]',
            f"      }} ins(%gt : {gb_step_ty}) outs(%eg_e : {gb_step_ty}) {{",
            "      ^bb0(%g: f32, %o: f32):",
            "        %e = math.exp %g : f32",
            "        linalg.yield %e : f32",
            f"      }} -> {gb_step_ty}",
            f"      %kvm_e = tensor.empty() : {v_step_ty}",
            f"      %kvm_0 = linalg.fill ins(%zero : f32) outs(%kvm_e : {v_step_ty}) -> {v_step_ty}",
            "      %kv_mem = linalg.generic {",
            "        indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>],",
            '        iterator_types = ["parallel", "parallel", "reduction", "parallel"]',
            f"      }} ins(%st, %eg, %kt : {st_ty}, {gb_step_ty}, {qk_step_ty}) outs(%kvm_0 : {v_step_ty}) {{",
            "      ^bb0(%s: f32, %e: f32, %k: f32, %a: f32):",
            "        %sd = arith.mulf %s, %e : f32",
            "        %p = arith.mulf %sd, %k : f32",
            "        %r = arith.addf %a, %p : f32",
            "        linalg.yield %r : f32",
            f"      }} -> {v_step_ty}",
            f"      %delta_e = tensor.empty() : {v_step_ty}",
            "      %delta = linalg.generic {",
            "        indexing_maps = [affine_map<(b, h, v) -> (b, h, v)>, affine_map<(b, h, v) -> (b, h, v)>, affine_map<(b, h, v) -> (b, h)>, affine_map<(b, h, v) -> (b, h, v)>],",
            '        iterator_types = ["parallel", "parallel", "parallel"]',
            f"      }} ins(%vt, %kv_mem, %bt : {v_step_ty}, {v_step_ty}, {gb_step_ty}) outs(%delta_e : {v_step_ty}) {{",
            "      ^bb0(%v: f32, %m: f32, %beta: f32, %o: f32):",
            "        %diff = arith.subf %v, %m : f32",
            "        %d = arith.mulf %diff, %beta : f32",
            "        linalg.yield %d : f32",
            f"      }} -> {v_step_ty}",
            f"      %st_next_e = tensor.empty() : {st_ty}",
            "      %st_next = linalg.generic {",
            "        indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>, affine_map<(b, h, k, v) -> (b, h, k, v)>],",
            '        iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
            f"      }} ins(%st, %eg, %kt, %delta : {st_ty}, {gb_step_ty}, {qk_step_ty}, {v_step_ty}) outs(%st_next_e : {st_ty}) {{",
            "      ^bb0(%s: f32, %e: f32, %k: f32, %d: f32, %o: f32):",
            "        %sd = arith.mulf %s, %e : f32",
            "        %upd = arith.mulf %k, %d : f32",
            "        %sn = arith.addf %sd, %upd : f32",
            "        linalg.yield %sn : f32",
            f"      }} -> {st_ty}",
            f"      %yt_e = tensor.empty() : {v_step_ty}",
            f"      %yt_0 = linalg.fill ins(%zero : f32) outs(%yt_e : {v_step_ty}) -> {v_step_ty}",
            "      %yt = linalg.generic {",
            "        indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>],",
            '        iterator_types = ["parallel", "parallel", "reduction", "parallel"]',
            f"      }} ins(%st_next, %qt : {st_ty}, {qk_step_ty}) outs(%yt_0 : {v_step_ty}) {{",
            "      ^bb0(%s: f32, %q: f32, %a: f32):",
            "        %p = arith.mulf %s, %q : f32",
            "        %r = arith.addf %a, %p : f32",
            "        linalg.yield %r : f32",
            f"      }} -> {v_step_ty}",
            f"      %acc_next = tensor.insert_slice %yt into %acc[0, %t, 0, 0] [1, 1, {hv}, {dv}] [1, 1, 1, 1] : {v_step_ty} into {v_f32_ty}",
            f"      scf.yield %st_next, %acc_next : {st_ty}, {v_f32_ty}",
            "    }",
        ]
    )

    if in_dt == "f32":
        lines.append(f"    return %out_f32, %st_final : {out_ty}, {st_ty}")
    else:
        lines.extend(
            [
                f"    %out_cast_e = tensor.empty(%seq) : {out_ty}",
                "    %out_cast = linalg.generic {",
                "      indexing_maps = [affine_map<(b, s, h, d) -> (b, s, h, d)>, affine_map<(b, s, h, d) -> (b, s, h, d)>],",
                '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                f"    }} ins(%out_f32 : {v_f32_ty}) outs(%out_cast_e : {out_ty}) {{",
                f"    ^bb0(%x: f32, %o: {in_dt}):",
                f"      %xc = arith.truncf %x : f32 to {in_dt}",
                f"      linalg.yield %xc : {in_dt}",
                f"    }} -> {out_ty}",
                f"    return %out_cast, %st_final : {out_ty}, {st_ty}",
            ]
        )
    lines.append("  }")
    return "\n".join(lines)


def _build_gdn_m1_helper_mlir(
    fn_name: str,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    in_dt: str,
    use_l2norm: bool,
    eps: float,
) -> str:
    """Emits a zero-loop, 100%-static single-step (M=1) Gated Delta Rule helper for `@decode`."""
    q_in_ty = f"tensor<1x1x{hk}x{dk}x{in_dt}>"
    k_in_ty = f"tensor<1x1x{hk}x{dk}x{in_dt}>"
    v_in_ty = f"tensor<1x1x{hv}x{dv}x{in_dt}>"
    g_in_ty = f"tensor<1x1x{hv}xf32>"
    b_in_ty = f"tensor<1x1x{hv}x{in_dt}>"
    st_ty = f"tensor<1x{hv}x{dk}x{dv}xf32>"
    out_ty = f"tensor<1x1x{hv}x{dv}x{in_dt}>"

    q_3d_in_ty = f"tensor<1x{hk}x{dk}x{in_dt}>"
    v_3d_in_ty = f"tensor<1x{hv}x{dv}x{in_dt}>"
    b_2d_in_ty = f"tensor<1x{hv}x{in_dt}>"
    qk_step_ty = f"tensor<1x{hv}x{dk}xf32>"
    v_step_ty = f"tensor<1x{hv}x{dv}xf32>"
    gb_step_ty = f"tensor<1x{hv}xf32>"
    scale_val = dk ** -0.5

    lines = [
        f"  func.func private @{fn_name}(%q_in: {q_in_ty}, %k_in: {k_in_ty}, %v_in: {v_in_ty}, %g_in: {g_in_ty}, %b_in: {b_in_ty}, %st_in: {st_ty}) -> ({out_ty}, {st_ty}) {{",
        "    %zero = arith.constant 0.000000e+00 : f32",
        f"    %scale = arith.constant {scale_val:.9e} : f32",
        f"    %eps = arith.constant {eps:.9e} : f32",
        f"    %q3 = tensor.collapse_shape %q_in [[0, 1], [2], [3]] : {q_in_ty} into {q_3d_in_ty}",
        f"    %k3 = tensor.collapse_shape %k_in [[0, 1], [2], [3]] : {k_in_ty} into {q_3d_in_ty}",
        f"    %v3 = tensor.collapse_shape %v_in [[0, 1], [2], [3]] : {v_in_ty} into {v_3d_in_ty}",
        f"    %gt = tensor.collapse_shape %g_in [[0, 1], [2]] : {g_in_ty} into {gb_step_ty}",
        f"    %b2 = tensor.collapse_shape %b_in [[0, 1], [2]] : {b_in_ty} into {b_2d_in_ty}",
    ]

    def _emit_cast_3d(src: str, src_ty: str, dst: str, dst_h: int, src_h: int, dim: int) -> None:
        dst_ty = f"tensor<1x{dst_h}x{dim}xf32>"
        if src_h == dst_h and in_dt == "f32":
            lines.append(f"    {dst} = tensor.cast {src} : {src_ty} to {dst_ty}")
            return
        if src_h == dst_h:
            lines.extend(
                [
                    f"    {dst}_e = tensor.empty() : {dst_ty}",
                    f"    {dst} = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, h, d) -> (b, h, d)>, affine_map<(b, h, d) -> (b, h, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel"]',
                    f"    }} ins({src} : {src_ty}) outs({dst}_e : {dst_ty}) {{",
                    f"    ^bb0(%x: {in_dt}, %o: f32):",
                    f"      %xf = arith.extf %x : {in_dt} to f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {dst_ty}",
                ]
            )
        else:
            rep = dst_h // src_h
            exp_ty = f"tensor<1x{src_h}x{rep}x{dim}xf32>"
            lines.extend(
                [
                    f"    {dst}_e4 = tensor.empty() : {exp_ty}",
                    f"    {dst}_4 = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, h, r, d) -> (b, h, d)>, affine_map<(b, h, r, d) -> (b, h, r, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                    f"    }} ins({src} : {src_ty}) outs({dst}_e4 : {exp_ty}) {{",
                    f"    ^bb0(%x: {in_dt}, %o: f32):",
                    f"      %xf = arith.extf %x : {in_dt} to f32" if in_dt != "f32" else "      %xf = arith.addf %x, %zero : f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {exp_ty}",
                    f"    {dst} = tensor.collapse_shape {dst}_4 [[0], [1, 2], [3]] : {exp_ty} into {dst_ty}",
                ]
            )

    _emit_cast_3d("%q3", q_3d_in_ty, "%q_raw", hv, hk, dk)
    _emit_cast_3d("%k3", q_3d_in_ty, "%k_raw", hv, hk, dk)
    _emit_cast_3d("%v3", v_3d_in_ty, "%vt", hv, hv, dv)

    if in_dt == "f32":
        lines.append(f"    %bt = tensor.cast %b2 : {b_2d_in_ty} to {gb_step_ty}")
    else:
        lines.extend(
            [
                f"    %bt_e = tensor.empty() : {gb_step_ty}",
                "    %bt = linalg.generic {",
                "      indexing_maps = [affine_map<(b, h) -> (b, h)>, affine_map<(b, h) -> (b, h)>],",
                '      iterator_types = ["parallel", "parallel"]',
                f"    }} ins(%b2 : {b_2d_in_ty}) outs(%bt_e : {gb_step_ty}) {{",
                f"    ^bb0(%x: {in_dt}, %o: f32):",
                f"      %xf = arith.extf %x : {in_dt} to f32",
                "      linalg.yield %xf : f32",
                f"    }} -> {gb_step_ty}",
            ]
        )

    if use_l2norm:
        for prefix, src, apply_scale in (("%q", "%q_raw", True), ("%k", "%k_raw", False)):
            lines.extend(
                [
                    f"    {prefix}_red_e = tensor.empty() : {gb_step_ty}",
                    f"    {prefix}_red_0 = linalg.fill ins(%zero : f32) outs({prefix}_red_e : {gb_step_ty}) -> {gb_step_ty}",
                    f"    {prefix}_sq = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, h, d) -> (b, h, d)>, affine_map<(b, h, d) -> (b, h)>],",
                    '      iterator_types = ["parallel", "parallel", "reduction"]',
                    f"    }} ins({src} : {qk_step_ty}) outs({prefix}_red_0 : {gb_step_ty}) {{",
                    "    ^bb0(%x: f32, %acc: f32):",
                    "      %sq = arith.mulf %x, %x : f32",
                    "      %s = arith.addf %acc, %sq : f32",
                    "      linalg.yield %s : f32",
                    f"    }} -> {gb_step_ty}",
                    f"    {prefix}_norm_e = tensor.empty() : {qk_step_ty}",
                    f"    {prefix}t = linalg.generic {{",
                    "      indexing_maps = [affine_map<(b, h, d) -> (b, h, d)>, affine_map<(b, h, d) -> (b, h)>, affine_map<(b, h, d) -> (b, h, d)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel"]',
                    f"    }} ins({src}, {prefix}_sq : {qk_step_ty}, {gb_step_ty}) outs({prefix}_norm_e : {qk_step_ty}) {{",
                    "    ^bb0(%x: f32, %sq: f32, %o: f32):",
                    "      %se = arith.addf %sq, %eps : f32",
                    "      %inv = math.rsqrt %se : f32",
                    "      %xn = arith.mulf %x, %inv : f32",
                    "      %xf = arith.mulf %xn, %scale : f32" if apply_scale else "      %xf = arith.addf %xn, %zero : f32",
                    "      linalg.yield %xf : f32",
                    f"    }} -> {qk_step_ty}",
                ]
            )
    else:
        lines.extend(
            [
                f"    %q_sc_e = tensor.empty() : {qk_step_ty}",
                "    %qt = linalg.generic {",
                "      indexing_maps = [affine_map<(b, h, d) -> (b, h, d)>, affine_map<(b, h, d) -> (b, h, d)>],",
                '      iterator_types = ["parallel", "parallel", "parallel"]',
                f"    }} ins(%q_raw : {qk_step_ty}) outs(%q_sc_e : {qk_step_ty}) {{",
                "    ^bb0(%x: f32, %o: f32):",
                "      %xf = arith.mulf %x, %scale : f32",
                "      linalg.yield %xf : f32",
                f"    }} -> {qk_step_ty}",
                f"    %kt = tensor.cast %k_raw : {qk_step_ty} to {qk_step_ty}",
            ]
        )

    lines.extend(
        [
            f"    %eg_e = tensor.empty() : {gb_step_ty}",
            "    %eg = linalg.generic {",
            "      indexing_maps = [affine_map<(b, h) -> (b, h)>, affine_map<(b, h) -> (b, h)>],",
            '      iterator_types = ["parallel", "parallel"]',
            f"    }} ins(%gt : {gb_step_ty}) outs(%eg_e : {gb_step_ty}) {{",
            "    ^bb0(%g: f32, %o: f32):",
            "      %e = math.exp %g : f32",
            "      linalg.yield %e : f32",
            f"    }} -> {gb_step_ty}",
            f"    %kvm_e = tensor.empty() : {v_step_ty}",
            f"    %kvm_0 = linalg.fill ins(%zero : f32) outs(%kvm_e : {v_step_ty}) -> {v_step_ty}",
            "    %kv_mem = linalg.generic {",
            "      indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>],",
            '      iterator_types = ["parallel", "parallel", "reduction", "parallel"]',
            f"    }} ins(%st_in, %eg, %kt : {st_ty}, {gb_step_ty}, {qk_step_ty}) outs(%kvm_0 : {v_step_ty}) {{",
            "    ^bb0(%s: f32, %e: f32, %k: f32, %a: f32):",
            "      %sd = arith.mulf %s, %e : f32",
            "      %p = arith.mulf %sd, %k : f32",
            "      %r = arith.addf %a, %p : f32",
            "      linalg.yield %r : f32",
            f"    }} -> {v_step_ty}",
            f"    %delta_e = tensor.empty() : {v_step_ty}",
            "    %delta = linalg.generic {",
            "      indexing_maps = [affine_map<(b, h, v) -> (b, h, v)>, affine_map<(b, h, v) -> (b, h, v)>, affine_map<(b, h, v) -> (b, h)>, affine_map<(b, h, v) -> (b, h, v)>],",
            '      iterator_types = ["parallel", "parallel", "parallel"]',
            f"    }} ins(%vt, %kv_mem, %bt : {v_step_ty}, {v_step_ty}, {gb_step_ty}) outs(%delta_e : {v_step_ty}) {{",
            "    ^bb0(%v: f32, %m: f32, %beta: f32, %o: f32):",
            "      %diff = arith.subf %v, %m : f32",
            "      %d = arith.mulf %diff, %beta : f32",
            "      linalg.yield %d : f32",
            f"    }} -> {v_step_ty}",
            f"    %st_next_e = tensor.empty() : {st_ty}",
            "    %st_next = linalg.generic {",
            "      indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>, affine_map<(b, h, k, v) -> (b, h, k, v)>],",
            '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
            f"    }} ins(%st_in, %eg, %kt, %delta : {st_ty}, {gb_step_ty}, {qk_step_ty}, {v_step_ty}) outs(%st_next_e : {st_ty}) {{",
            "    ^bb0(%s: f32, %e: f32, %k: f32, %d: f32, %o: f32):",
            "      %sd = arith.mulf %s, %e : f32",
            "      %upd = arith.mulf %k, %d : f32",
            "      %sn = arith.addf %sd, %upd : f32",
            "      linalg.yield %sn : f32",
            f"    }} -> {st_ty}",
            f"    %yt_e = tensor.empty() : {v_step_ty}",
            f"    %yt_0 = linalg.fill ins(%zero : f32) outs(%yt_e : {v_step_ty}) -> {v_step_ty}",
            "    %yt = linalg.generic {",
            "      indexing_maps = [affine_map<(b, h, k, v) -> (b, h, k, v)>, affine_map<(b, h, k, v) -> (b, h, k)>, affine_map<(b, h, k, v) -> (b, h, v)>],",
            '      iterator_types = ["parallel", "parallel", "reduction", "parallel"]',
            f"    }} ins(%st_next, %qt : {st_ty}, {qk_step_ty}) outs(%yt_0 : {v_step_ty}) {{",
            "    ^bb0(%s: f32, %q: f32, %a: f32):",
            "      %p = arith.mulf %s, %q : f32",
            "      %r = arith.addf %a, %p : f32",
            "      linalg.yield %r : f32",
            f"    }} -> {v_step_ty}",
        ]
    )

    if in_dt == "f32":
        lines.extend(
            [
                f"    %out_4d = tensor.expand_shape %yt [[0, 1], [2], [3]] output_shape [1, 1, {hv}, {dv}] : {v_step_ty} into {out_ty}",
                f"    return %out_4d, %st_next : {out_ty}, {st_ty}",
            ]
        )
    else:
        lines.extend(
            [
                f"    %yt_c_e = tensor.empty() : {v_3d_in_ty}",
                "    %yt_c = linalg.generic {",
                "      indexing_maps = [affine_map<(b, h, d) -> (b, h, d)>, affine_map<(b, h, d) -> (b, h, d)>],",
                '      iterator_types = ["parallel", "parallel", "parallel"]',
                f"    }} ins(%yt : {v_step_ty}) outs(%yt_c_e : {v_3d_in_ty}) {{",
                f"    ^bb0(%x: f32, %o: {in_dt}):",
                f"      %xc = arith.truncf %x : f32 to {in_dt}",
                f"      linalg.yield %xc : {in_dt}",
                f"    }} -> {v_3d_in_ty}",
                f"    %out_4d = tensor.expand_shape %yt_c [[0, 1], [2], [3]] output_shape [1, 1, {hv}, {dv}] : {v_3d_in_ty} into {out_ty}",
                f"    return %out_4d, %st_next : {out_ty}, {st_ty}",
            ]
        )
    lines.append("  }")
    return "\n".join(lines)


def _sanitize_global_sym(key: str) -> str:
    return "__w_" + re.sub(r"[^A-Za-z0-9_]", "_", key)


def _format_dense_floats(data: Any) -> str:
    if isinstance(data, list):
        return "[" + ", ".join(_format_dense_floats(x) for x in data) + "]"
    return f"{float(data):.9e}"


def lower_llm_mlir_to_iree(
    llm_mlir: str,
    manifest: dict[str, Any],
    weights_index: dict[str, Any],
    *,
    options: IREELoweringOptions | None = None,
) -> str:
    """Transforms nested `llm` + `torch` MLIR into standalone IREE Input MLIR."""
    opts = options or IREELoweringOptions()
    model_name = manifest["model_name"]
    weights_meta = weights_index.get("weights", {})
    max_seq = opts.max_cache_len

    # Pass 1: Collect all referenced external weights & inline computed buffers
    global_decls: dict[str, str] = {}
    inline_buffer_consts: dict[str, tuple[str, str]] = {}  # key -> (dense_attr, builtin_ty)

    for line in llm_mlir.splitlines():
        wm = _WEIGHT_REF_RE.match(line)
        if not wm:
            continue
        _ssa, raw_key, wty = wm.groups()
        builtin_ty = _weight_to_builtin(wty)
        meta = weights_meta.get(raw_key, {})
        canonical_key = meta.get("tied_to", raw_key)
        canonical_meta = weights_meta.get(canonical_key, meta)

        if canonical_meta.get("shard") == "computed_buffer":
            if "inline_data" not in canonical_meta:
                raise ValueError(
                    f"Computed buffer {canonical_key!r} is missing 'inline_data' in weights_index.json; "
                    "re-run mlir-llm-export to record small computed buffers."
                )
            dense_str = _format_dense_floats(canonical_meta["inline_data"])
            inline_buffer_consts[raw_key] = (f"dense<{dense_str}>", builtin_ty)
        else:
            shard_dt = canonical_meta.get("dtype")
            if shard_dt:
                dims_part = builtin_ty[len("tensor<") : -1].rsplit("x", 1)
                shard_bty = (
                    f"tensor<{dims_part[0]}x{shard_dt}>"
                    if len(dims_part) == 2
                    else f"tensor<{shard_dt}>"
                )
            else:
                shard_bty = builtin_ty
            gsym = _sanitize_global_sym(canonical_key)
            if gsym not in global_decls:
                global_decls[gsym] = (
                    f'  util.global private @{gsym} = #flow.parameter.named<"{opts.parameter_scope}"::"{canonical_key}"> : {shard_bty}'
                )

    # Pass 2: Parse and lower each `llm.stage` into a public `func.func`
    lines = llm_mlir.splitlines()
    func_blocks: list[str] = []
    helper_funcs: dict[str, str] = {}
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        sm = _STAGE_START_RE.match(lines[i])
        if not sm:
            i += 1
            continue
        stage_name, stage_role = sm.groups()
        i += 1

        # Parse stage arguments block until `) -> (`
        raw_arg_lines: list[str] = []
        while i < n_lines and not lines[i].strip().startswith(") -> ("):
            raw_arg_lines.append(lines[i].strip().rstrip(","))
            i += 1
        i += 1  # skip `) -> (`

        # Parse stage results block until `) {`
        raw_res_lines: list[str] = []
        while i < n_lines and not lines[i].strip().startswith(")"):
            raw_res_lines.append(lines[i].strip().rstrip(","))
            i += 1
        i += 1  # skip `) {`

        # Collect stage body lines until matching `  }`
        body_lines: list[str] = []
        brace_depth = 1
        while i < n_lines and brace_depth > 0:
            cur = lines[i]
            # Count braces outside quotes
            in_q = False
            for ch in cur:
                if ch == '"':
                    in_q = not in_q
                elif not in_q:
                    if ch == "{":
                        brace_depth += 1
                    elif ch == "}":
                        brace_depth -= 1
            if brace_depth > 0:
                body_lines.append(cur)
            i += 1

        speculative_tokens = max(
            (int(p.get("speculative_tokens", 1)) for p in manifest.get("profiles", [])),
            default=1,
        )
        func_blocks.append(
            _lower_single_stage(
                stage_name=stage_name,
                stage_role=stage_role,
                raw_arg_lines=raw_arg_lines,
                raw_res_lines=raw_res_lines,
                body_lines=body_lines,
                weights_meta=weights_meta,
                inline_buffer_consts=inline_buffer_consts,
                opts=opts,
                max_seq=max_seq,
                speculative_tokens=speculative_tokens,
                helper_funcs=helper_funcs,
            )
        )

    # Pass 3: For multimodal models whose `prefill` stage expects `hidden_states`
    # (pre-merged text + modality embeddings), emit a tiny zero-copy `@__embed_tokens`
    # helper sharing the same external Safetensors embedding global so `IREELLMRuntime`
    # can compute token embeddings natively on device with zero extra weight loading.
    needs_embed_helper = any(
        s.get("role") == "prefill"
        and s.get("inputs")
        and s["inputs"][0].get("port") == "hidden_states"
        for s in manifest.get("stages", [])
    )
    if needs_embed_helper:
        embed_key: str | None = None
        for cand in (
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ):
            if cand in weights_meta:
                embed_key = cand
                break
        if embed_key is None:
            for k, meta in weights_meta.items():
                if k.endswith("embed_tokens.weight") and len(meta.get("shape", [])) == 2:
                    embed_key = k
                    break
        if embed_key is not None:
            meta = weights_meta[embed_key]
            canonical_key = meta.get("tied_to", embed_key)
            cmeta = weights_meta.get(canonical_key, meta)
            shape = cmeta.get("shape", [])
            dt = cmeta.get("dtype", "bf16")
            if len(shape) == 2:
                vocab, hidden = int(shape[0]), int(shape[1])
                w_bty = f"tensor<{vocab}x{hidden}x{dt}>"
                w_vty = f"!torch.vtensor<[{vocab},{hidden}],{dt}>"
                gsym = _sanitize_global_sym(canonical_key)
                if gsym not in global_decls:
                    global_decls[gsym] = (
                        f'  util.global private @{gsym} = #flow.parameter.named<"{opts.parameter_scope}"::"{canonical_key}"> : {w_bty}'
                    )
                func_blocks.append(
                    "\n".join(
                        [
                            f"  func.func @__embed_tokens(%ids_b: tensor<1x?xi64>) -> (tensor<1x?x{hidden}x{dt}>) {{",
                            f"    %w_b = util.global.load @{gsym} : {w_bty}",
                            f'    %w = "torch_c.from_builtin_tensor"(%w_b) : ({w_bty}) -> {w_vty}',
                            '    %ids = "torch_c.from_builtin_tensor"(%ids_b) : (tensor<1x?xi64>) -> !torch.vtensor<[1,?],si64>',
                            '    %m1 = "torch.constant.int"() <{value = -1 : i64}> : () -> !torch.int',
                            '    %f = "torch.constant.bool"() <{value = false}> : () -> !torch.bool',
                            f'    %out = "torch.aten.embedding"(%w, %ids, %m1, %f, %f) : ({w_vty}, !torch.vtensor<[1,?],si64>, !torch.int, !torch.bool, !torch.bool) -> !torch.vtensor<[1,?,{hidden}],{dt}>',
                            f'    %out_b = "torch_c.to_builtin_tensor"(%out) : (!torch.vtensor<[1,?,{hidden}],{dt}>) -> tensor<1x?x{hidden}x{dt}>',
                            f"    return %out_b : tensor<1x?x{hidden}x{dt}>",
                            "  }",
                        ]
                    )
                )

    out_lines = [f"module @{model_name} {{"]
    if global_decls:
        out_lines.extend(global_decls.values())
        out_lines.append("")
    if helper_funcs:
        out_lines.append("\n\n".join(helper_funcs.values()))
        out_lines.append("")
    out_lines.append("\n\n".join(func_blocks))
    out_lines.append("}")
    return "\n".join(out_lines) + "\n"


def _lower_single_stage(
    *,
    stage_name: str,
    stage_role: str = "prefill",
    raw_arg_lines: list[str],
    raw_res_lines: list[str],
    body_lines: list[str],
    weights_meta: dict[str, Any],
    inline_buffer_consts: dict[str, tuple[str, str]],
    opts: IREELoweringOptions,
    max_seq: int,
    speculative_tokens: int = 1,
    helper_funcs: dict[str, str] | None = None,
) -> str:
    has_kv_cache = any("!llm.kv_cache<" in line for line in raw_arg_lines)
    has_recurrent_scan = any("llm.recurrent_scan" in line for line in body_lines)
    has_any_state = has_kv_cache or any(
        ("!llm.conv_state<" in line or "!llm.recurrent_state<" in line)
        for line in raw_arg_lines
    )
    is_static_decode = (
        stage_role == "decode"
        and opts.specialize_decode_seq_len_one
        and speculative_tokens == 1
        and has_any_state
    )

    if is_static_decode:
        raw_arg_lines, raw_res_lines, body_lines = _specialize_decode_stage_seq1(
            raw_arg_lines, raw_res_lines, body_lines
        )

    func_args: list[str] = []
    state_arg_indices: list[int] = []
    entry_Lines: list[str] = (
        [
            "    %c0 = arith.constant 0 : index",
            "    %c1 = arith.constant 1 : index",
            "    %c2 = arith.constant 2 : index",
        ]
        if (has_kv_cache or has_recurrent_scan)
        else []
    )
    ssa_remap: dict[str, str] = {}
    kv_state_info: dict[str, tuple[str, int, int, str, int | None, int, bool]] = {}
    ring_prefill_active: dict[str, tuple[str, str, str, str, str]] = {}

    first_seq_builtin_arg: tuple[str, str] | None = None
    inserted_start_pos = False

    # Convert stage arguments:
    # - For stateful stages (KV/conv/recurrent states): replace batch_offset / slot_mapping
    #   with `%start_pos_i64 : i64` and convert state handles -> builtin tensors.
    # - For stateless stages (e.g. modality_encoder, projector, lm_head): preserve all
    #   !torch.vtensor arguments (including batch_offset/cu_seqlens for llm.token_select).
    for arg_line in raw_arg_lines:
        if not arg_line:
            continue
        port_part = ""
        if "{" in arg_line:
            decl_part, port_part = arg_line.split("{", 1)
        else:
            decl_part = arg_line
        ssa_name, ty_str = [x.strip() for x in decl_part.split(":", 1)]

        if has_any_state and "batch_offset" in port_part:
            if not inserted_start_pos:
                func_args.append("%start_pos_i64: i64")
                if has_kv_cache:
                    entry_Lines.append(
                        "    %start_pos_raw = arith.index_cast %start_pos_i64 : i64 to index"
                    )
                    entry_Lines.append(
                        f"    %start_pos = util.assume.int %start_pos_raw<umin = 0, umax = {max_seq}> : index"
                    )
                inserted_start_pos = True
            continue
        if has_any_state and "slot_mapping" in port_part:
            continue

        if ty_str.startswith("!torch.vtensor<"):
            b_ty, dims, _dt = _vtensor_to_builtin(ty_str)
            b_arg = f"{ssa_name}_b"
            func_args.append(f"{b_arg}: {b_ty}")
            entry_Lines.append(
                f'    {ssa_name} = "torch_c.from_builtin_tensor"({b_arg}) : ({b_ty}) -> {ty_str}'
            )
            if first_seq_builtin_arg is None and len(dims) >= 2:
                first_seq_builtin_arg = (b_arg, b_ty)
        elif ty_str.startswith("!llm.kv_cache<"):
            b_ty, heads, head_dim, dt, win, cap, is_ring = _kv_cache_to_builtin(ty_str, max_seq)
            state_arg_indices.append(len(func_args))
            func_args.append(f"{ssa_name}: {b_ty}")
            kv_state_info[ssa_name] = (b_ty, heads, head_dim, dt, win, cap, is_ring)
        elif ty_str.startswith("!llm.conv_state<"):
            b_ty, _, _, _ = _conv_state_to_builtin(ty_str)
            state_arg_indices.append(len(func_args))
            func_args.append(f"{ssa_name}: {b_ty}")
        elif ty_str.startswith("!llm.recurrent_state<"):
            b_ty, _, _, _ = _recurrent_state_to_builtin(ty_str)
            state_arg_indices.append(len(func_args))
            func_args.append(f"{ssa_name}: {b_ty}")
        else:
            raise ValueError(f"Unsupported stage argument type in IREE lowering: {ty_str!r}")

    # Optional prefill last-token-only logits optimization (`[1, 1, vocab]`)
    slice_last_token_logits = (
        opts.last_token_logits_only
        and stage_role == "prefill"
        and any("logits" in rl for rl in raw_res_lines[:1])
    )

    # Convert stage result types
    func_results: list[str] = []
    func_result_decls: list[str] = []
    res_vtensor_info: list[tuple[str, str] | None] = []
    state_res_ord = 0
    for r_ord, res_line in enumerate(raw_res_lines):
        if not res_line:
            continue
        ty_part = res_line.split("{", 1)[0].strip()
        if ty_part.startswith("!torch.vtensor<"):
            if r_ord == 0 and slice_last_token_logits:
                ty_part = _specialize_vtensor_seq1(ty_part)
            b_ty, _, _ = _vtensor_to_builtin(ty_part)
            res_vtensor_info.append((ty_part, b_ty))
            func_results.append(b_ty)
            func_result_decls.append(b_ty)
        elif ty_part.startswith(("!llm.kv_cache<", "!llm.conv_state<", "!llm.recurrent_state<")):
            if ty_part.startswith("!llm.kv_cache<"):
                b_ty, _, _, _, _, _, _ = _kv_cache_to_builtin(ty_part, max_seq)
            elif ty_part.startswith("!llm.conv_state<"):
                b_ty, _, _, _ = _conv_state_to_builtin(ty_part)
            else:
                b_ty, _, _, _ = _recurrent_state_to_builtin(ty_part)
            res_vtensor_info.append(None)
            func_results.append(b_ty)
            if opts.tie_inplace_state_buffers and state_res_ord < len(state_arg_indices):
                tied_idx = state_arg_indices[state_res_ord]
                func_result_decls.append(f"{b_ty} {{iree.abi.tied = {tied_idx} : index}}")
            else:
                func_result_decls.append(b_ty)
            state_res_ord += 1
        else:
            raise ValueError(f"Unsupported stage result type in IREE lowering: {ty_part!r}")

    # Emit sequence length & shared causal mask (skipped completely in static M=1 decode!)
    has_full_prefill_attn = False
    if has_kv_cache:
        attn_dt = next(iter(kv_state_info.values()))[3] if kv_state_info else "bf16"
        neg_inf_lit = "-3.38953139e+38" if attn_dt == "f32" else "-3.38e+38"
        if attn_dt == "f16":
            neg_inf_lit = "-6.5504e+04"

        if is_static_decode:
            entry_Lines.extend(
                [
                    "    %q_len = arith.constant 1 : index",
                    "    %total_len = arith.addi %start_pos, %c1 : index",
                    f"    %zero_mask_val = arith.constant 0.0 : {attn_dt}",
                ]
            )
        else:
            assert first_seq_builtin_arg is not None
            seq_arg_ssa, seq_arg_ty = first_seq_builtin_arg
            seq_dim_idx = 2 if seq_arg_ty.count("x") >= 3 and "xi64" in seq_arg_ty else 1
            entry_Lines.append(f"    %c_seq_ax = arith.constant {seq_dim_idx} : index")
            entry_Lines.extend(
                [
                    f"    %q_len_raw = tensor.dim {seq_arg_ssa}, %c_seq_ax : {seq_arg_ty}",
                    f"    %q_len = util.assume.int %q_len_raw<umin = 1, umax = {max_seq}> : index",
                    "    %total_len = arith.addi %start_pos, %q_len : index",
                    f"    %zero_mask_val = arith.constant 0.0 : {attn_dt}",
                    f"    %neginf_mask_val = arith.constant {neg_inf_lit} : {attn_dt}",
                    f"    %mask_empty = tensor.empty(%q_len, %total_len) : tensor<1x1x1x?x?x{attn_dt}>",
                    "    %causal_mask = linalg.generic {",
                    "      indexing_maps = [affine_map<(b, h, g, m, n) -> (b, h, g, m, n)>],",
                    '      iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]',
                    f"    }} outs(%mask_empty : tensor<1x1x1x?x?x{attn_dt}>) {{",
                    f"    ^bb0(%out_elem: {attn_dt}):",
                    "      %m_idx = linalg.index 3 : index",
                    "      %n_idx = linalg.index 4 : index",
                    "      %abs_q = arith.addi %start_pos, %m_idx : index",
                    "      %valid = arith.cmpi ule, %n_idx, %abs_q : index",
                    f"      %sel = arith.select %valid, %zero_mask_val, %neginf_mask_val : {attn_dt}",
                    f"      linalg.yield %sel : {attn_dt}",
                    f"    }} -> tensor<1x1x1x?x?x{attn_dt}>",
                ]
            )
            has_full_prefill_attn = True
            _ = has_full_prefill_attn

    def _remap_tok(ssa: str) -> str:
        cur = ssa
        while cur in ssa_remap:
            cur = ssa_remap[cur]
        return cur

    ssa_token_re = re.compile(r"(%[\w$.-]+)")

    def _remap_line(text: str) -> str:
        return ssa_token_re.sub(lambda m: _remap_tok(m.group(1)), text)

    weight_builtin_ssa: dict[str, tuple[str, str]] = {}
    layer_result_stack: list[list[str]] = []
    out_body: list[str] = list(entry_Lines)
    uid = [0]

    def _next_id() -> int:
        v = uid[0]
        uid[0] += 1
        return v

    line_idx = 0
    num_body_lines = len(body_lines)
    while line_idx < num_body_lines:
        raw_line = body_lines[line_idx]
        line_idx += 1
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue

        # 1. llm.layer header -> inline body directly, record result SSAs on stack
        lm = _LAYER_START_RE.match(raw_line)
        if lm:
            lhs_str = lm.group(1) or ""
            res_ssas = [x.strip() for x in lhs_str.split(",") if x.strip()]
            layer_result_stack.append(res_ssas)
            continue

        # 2. llm.yield inside inlined llm.layer -> bind layer result SSAs to yielded values
        ym = _YIELD_RE.match(raw_line)
        if ym and layer_result_stack:
            yield_vals = [_remap_tok(x.strip()) for x in ym.group(1).split(",")]
            res_ssas = layer_result_stack.pop()
            for r_ssa, y_val in zip(res_ssas, yield_vals):
                ssa_remap[r_ssa] = y_val
                if y_val in kv_state_info:
                    kv_state_info[r_ssa] = kv_state_info[y_val]
            continue

        # Skip closing `}` of inlined `llm.layer`
        if stripped == "}":
            continue

        # 3. llm.weight_ref -> util.global.load
        wm = _WEIGHT_REF_RE.match(raw_line)
        if wm:
            w_ssa, raw_key, wty = wm.groups()
            b_ty = _weight_to_builtin(wty)
            n = _next_id()
            b_ssa = f"{w_ssa}_b_{n}"
            if raw_key in inline_buffer_consts:
                dense_attr, c_ty = inline_buffer_consts[raw_key]
                out_body.append(f"    {b_ssa} = arith.constant {dense_attr} : {c_ty}")
            else:
                meta = weights_meta.get(raw_key, {})
                canonical_key = meta.get("tied_to", raw_key)
                cmeta = weights_meta.get(canonical_key, meta)
                gsym = _sanitize_global_sym(canonical_key)
                req_parts = b_ty[len("tensor<") : -1].split("x")
                req_dt = req_parts[-1]
                dims = req_parts[:-1]
                shard_dt = cmeta.get("dtype", req_dt)
                shard_bty = (
                    f"tensor<{'x'.join(dims)}x{shard_dt}>" if dims else f"tensor<{shard_dt}>"
                )
                if shard_dt == req_dt:
                    out_body.append(f"    {b_ssa} = util.global.load @{gsym} : {b_ty}")
                else:
                    raw_ssa = f"{w_ssa}_raw_{n}"
                    empty_ssa = f"{w_ssa}_ce_{n}"
                    rank = len(dims)
                    idx_vars = ", ".join(f"d{k}" for k in range(rank))
                    iter_tys = ", ".join('"parallel"' for _ in range(rank))
                    amap = f"affine_map<({idx_vars}) -> ({idx_vars})>"
                    cast_op = (
                        "arith.truncf"
                        if (shard_dt == "f32" and req_dt in ("bf16", "f16"))
                        else "arith.extf"
                    )
                    out_body.extend(
                        [
                            f"    {raw_ssa} = util.global.load @{gsym} : {shard_bty}",
                            f"    {empty_ssa} = tensor.empty() : {b_ty}",
                            f"    {b_ssa} = linalg.generic {{",
                            f"      indexing_maps = [{amap}, {amap}],",
                            f"      iterator_types = [{iter_tys}]",
                            f"    }} ins({raw_ssa} : {shard_bty}) outs({empty_ssa} : {b_ty}) {{",
                            f"    ^bb0(%in_e: {shard_dt}, %out_e: {req_dt}):",
                            f"      %c_e = {cast_op} %in_e : {shard_dt} to {req_dt}",
                            f"      linalg.yield %c_e : {req_dt}",
                            f"    }} -> {b_ty}",
                        ]
                    )
            weight_builtin_ssa[w_ssa] = (b_ssa, b_ty)
            continue

        # 4. builtin.unrealized_conversion_cast %w : !llm.weight -> !torch.vtensor
        cm = _CAST_WEIGHT_RE.match(raw_line)
        if cm:
            dst_ssa, src_w_ssa, _wty, dst_vty = cm.groups()
            b_ssa, b_ty = weight_builtin_ssa[_remap_tok(src_w_ssa)]
            out_body.append(
                f'    {dst_ssa} = "torch_c.from_builtin_tensor"({b_ssa}) : ({b_ty}) -> {dst_vty}'
            )
            continue

        # 5. llm.embedding -> torch_c.from_builtin_tensor + torch.aten.embedding
        em = _EMBEDDING_RE.match(raw_line)
        if em:
            out_ssa, ids_ssa, w_ssa, ids_ty, _wty, out_vty = em.groups()
            ids_ssa = _remap_tok(ids_ssa)
            b_ssa, b_ty = weight_builtin_ssa[_remap_tok(w_ssa)]
            _, dims, dt = _vtensor_to_builtin(out_vty)
            w_dims = b_ty[len("tensor<") : -1].split("x")[:-1]
            w_vty = f"!torch.vtensor<[{','.join(w_dims)}],{dt}>"
            n = _next_id()
            wt_ssa = f"%emb_wt_{n}"
            m1_ssa = f"%emb_m1_{n}"
            false_ssa = f"%emb_f_{n}"
            out_body.extend(
                [
                    f'    {wt_ssa} = "torch_c.from_builtin_tensor"({b_ssa}) : ({b_ty}) -> {w_vty}',
                    f'    {m1_ssa} = "torch.constant.int"() <{{value = -1 : i64}}> : () -> !torch.int',
                    f'    {false_ssa} = "torch.constant.bool"() <{{value = false}}> : () -> !torch.bool',
                    f'    {out_ssa} = "torch.aten.embedding"({wt_ssa}, {ids_ssa}, {m1_ssa}, {false_ssa}, {false_ssa}) : ({w_vty}, {ids_ty.strip()}, !torch.int, !torch.bool, !torch.bool) -> {out_vty}',
                ]
            )
            continue

        # 6. llm.state_update -> dense insert_slice or O(w) ring-buffer update
        sum_m = _STATE_UPDATE_RE.match(raw_line)
        if sum_m:
            (
                next_st_ssa,
                in_st_ssa,
                k_ssa,
                v_ssa,
                _off_ssa,
                kv_ty,
                k_vty,
                v_vty,
                _off_ty,
                _out_kv_ty,
            ) = sum_m.groups()
            in_st_ssa = _remap_tok(in_st_ssa)
            k_ssa = _remap_tok(k_ssa)
            v_ssa = _remap_tok(v_ssa)
            kv_bty, heads, head_dim, dt, win, cap, is_ring = _kv_cache_to_builtin(kv_ty, max_seq)
            k_bty, k_dims, _ = _vtensor_to_builtin(k_vty)
            v_bty, _, _ = _vtensor_to_builtin(v_vty)
            n = _next_id()
            kb = f"%k_b_{n}"
            vb = f"%v_b_{n}"
            out_body.append(f'    {kb} = "torch_c.to_builtin_tensor"({k_ssa}) : ({k_vty}) -> {k_bty}')
            out_body.append(f'    {vb} = "torch_c.to_builtin_tensor"({v_ssa}) : ({v_vty}) -> {v_bty}')

            if is_ring:
                c_cap = f"%c_cap_{n}"
                out_body.append(f"    {c_cap} = arith.constant {cap} : index")
                if is_static_decode:
                    slot = f"%ring_slot_{n}"
                    tmp_kv = f"%kv_mid_{n}"
                    out_body.extend(
                        [
                            f"    {slot} = arith.remui %start_pos, {c_cap} : index",
                            f"    {tmp_kv} = tensor.insert_slice {kb} into {in_st_ssa}[0, 0, 0, {slot}, 0] [1, 1, {heads}, 1, {head_dim}] [1, 1, 1, 1, 1] : {k_bty} into {kv_bty}",
                            f"    {next_st_ssa} = tensor.insert_slice {vb} into {tmp_kv}[1, 0, 0, {slot}, 0] [1, 1, {heads}, 1, {head_dim}] [1, 1, 1, 1, 1] : {v_bty} into {kv_bty}",
                        ]
                    )
                else:
                    # Prefill on O(w) ring buffer: assemble chronological `[prev_len + q_len]`
                    # for intra-prefill attention and commit trailing tokens modulo `cap`!
                    one_tok_ty = f"tensor<1x{heads}x1x{head_dim}x{dt}>"
                    act_ty = f"tensor<1x{heads}x?x{head_dim}x{dt}>"
                    prev_len = f"%ring_prev_{n}"
                    base_pos = f"%ring_base_{n}"
                    act_len = f"%ring_act_len_{n}"
                    out_body.extend(
                        [
                            f"    {prev_len} = arith.minui %start_pos, {c_cap} : index",
                            f"    {base_pos} = arith.subi %start_pos, {prev_len} : index",
                            f"    {act_len} = arith.addi {prev_len}, %q_len : index",
                            f"    %ka_e_{n} = tensor.empty({act_len}) : {act_ty}",
                            f"    %va_e_{n} = tensor.empty({act_len}) : {act_ty}",
                            f"    %k_act_{n} = linalg.generic {{",
                            "      indexing_maps = [affine_map<(b, h, t, d) -> (b, h, t, d)>],",
                            '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                            f"    }} outs(%ka_e_{n} : {act_ty}) {{",
                            f"    ^bb0(%oe_k: {dt}):",
                            "      %hi_k = linalg.index 1 : index",
                            "      %ti_k = linalg.index 2 : index",
                            "      %di_k = linalg.index 3 : index",
                            f"      %isp_k = arith.cmpi ult, %ti_k, {prev_len} : index",
                            f"      %rp_k = arith.addi {base_pos}, %ti_k : index",
                            f"      %rs_k = arith.remui %rp_k, {c_cap} : index",
                            f"      %ts_k = arith.subi %ti_k, {prev_len} : index",
                            "      %qt_k = arith.select %isp_k, %c0, %ts_k : index",
                            f"      %ev_k = tensor.extract {in_st_ssa}[%c0, %c0, %hi_k, %rs_k, %di_k] : {kv_bty}",
                            f"      %qv_k = tensor.extract {kb}[%c0, %hi_k, %qt_k, %di_k] : {k_bty}",
                            f"      %yv_k = arith.select %isp_k, %ev_k, %qv_k : {dt}",
                            f"      linalg.yield %yv_k : {dt}",
                            f"    }} -> {act_ty}",
                            f"    %v_act_{n} = linalg.generic {{",
                            "      indexing_maps = [affine_map<(b, h, t, d) -> (b, h, t, d)>],",
                            '      iterator_types = ["parallel", "parallel", "parallel", "parallel"]',
                            f"    }} outs(%va_e_{n} : {act_ty}) {{",
                            f"    ^bb0(%oe_v: {dt}):",
                            "      %hi_v = linalg.index 1 : index",
                            "      %ti_v = linalg.index 2 : index",
                            "      %di_v = linalg.index 3 : index",
                            f"      %isp_v = arith.cmpi ult, %ti_v, {prev_len} : index",
                            f"      %rp_v = arith.addi {base_pos}, %ti_v : index",
                            f"      %rs_v = arith.remui %rp_v, {c_cap} : index",
                            f"      %ts_v = arith.subi %ti_v, {prev_len} : index",
                            "      %qt_v = arith.select %isp_v, %c0, %ts_v : index",
                            f"      %ev_v = tensor.extract {in_st_ssa}[%c1, %c0, %hi_v, %rs_v, %di_v] : {kv_bty}",
                            f"      %qv_v = tensor.extract {vb}[%c0, %hi_v, %qt_v, %di_v] : {v_bty}",
                            f"      %yv_v = arith.select %isp_v, %ev_v, %qv_v : {dt}",
                            f"      linalg.yield %yv_v : {dt}",
                            f"    }} -> {act_ty}",
                            f"    {next_st_ssa} = scf.for %wi_{n} = %c0 to %q_len step %c1 iter_args(%kv_it = {in_st_ssa}) -> ({kv_bty}) {{",
                            f"      %wpos_{n} = arith.addi %start_pos, %wi_{n} : index",
                            f"      %wslot_{n} = arith.remui %wpos_{n}, {c_cap} : index",
                            f"      %kt1_{n} = tensor.extract_slice {kb}[0, 0, %wi_{n}, 0] [1, {heads}, 1, {head_dim}] [1, 1, 1, 1] : {k_bty} to {one_tok_ty}",
                            f"      %vt1_{n} = tensor.extract_slice {vb}[0, 0, %wi_{n}, 0] [1, {heads}, 1, {head_dim}] [1, 1, 1, 1] : {v_bty} to {one_tok_ty}",
                            f"      %kvm1_{n} = tensor.insert_slice %kt1_{n} into %kv_it[0, 0, 0, %wslot_{n}, 0] [1, 1, {heads}, 1, {head_dim}] [1, 1, 1, 1, 1] : {one_tok_ty} into {kv_bty}",
                            f"      %kvm2_{n} = tensor.insert_slice %vt1_{n} into %kvm1_{n}[1, 0, 0, %wslot_{n}, 0] [1, 1, {heads}, 1, {head_dim}] [1, 1, 1, 1, 1] : {one_tok_ty} into {kv_bty}",
                            f"      scf.yield %kvm2_{n} : {kv_bty}",
                            "    }",
                        ]
                    )
                    ring_prefill_active[next_st_ssa] = (
                        f"%k_act_{n}",
                        f"%v_act_{n}",
                        prev_len,
                        act_len,
                        act_ty,
                    )
            else:
                q_sz = "1" if (is_static_decode or (len(k_dims) >= 3 and k_dims[2] == "1")) else "%q_len"
                tmp_kv = f"%kv_mid_{n}"
                out_body.extend(
                    [
                        f"    {tmp_kv} = tensor.insert_slice {kb} into {in_st_ssa}[0, 0, 0, %start_pos, 0] [1, 1, {heads}, {q_sz}, {head_dim}] [1, 1, 1, 1, 1] : {k_bty} into {kv_bty}",
                        f"    {next_st_ssa} = tensor.insert_slice {vb} into {tmp_kv}[1, 0, 0, %start_pos, 0] [1, 1, {heads}, {q_sz}, {head_dim}] [1, 1, 1, 1, 1] : {v_bty} into {kv_bty}",
                    ]
                )
            kv_state_info[next_st_ssa] = (kv_bty, heads, head_dim, dt, win, cap, is_ring)
            continue

        # 7. llm.attention -> 5D zero-copy GQA iree_linalg_ext.attention
        #    (mask-free static M=1 in @decode; O(w) ring-window aware!)
        am = _ATTENTION_RE.match(raw_line)
        if am:
            (
                out_ssa,
                q_ssa,
                kv_ssa,
                _off_ssa,
                props_str,
                q_vty,
                kv_ty,
                _off_ty,
                out_vty,
            ) = am.groups()
            q_ssa = _remap_tok(q_ssa)
            kv_ssa = _remap_tok(kv_ssa)
            q_bty, q_dims, dt = _vtensor_to_builtin(q_vty)
            kv_bty, kv_heads, head_dim, _, kv_win, kv_cap, kv_is_ring = _kv_cache_to_builtin(
                kv_ty, max_seq
            )
            q_heads = int(q_dims[1])
            group_size = q_heads // kv_heads
            q_is_static_1 = is_static_decode or (len(q_dims) >= 3 and q_dims[2] == "1")

            scale_m = re.search(r"scale\s*=\s*([0-9.eE+-]+)", props_str)
            scale_val = (
                float(scale_m.group(1))
                if scale_m
                else 1.0 / math.sqrt(float(head_dim))
            )
            win_m = re.search(r"window_size\s*=\s*(\d+)", props_str)
            attn_win = int(win_m.group(1)) if win_m else kv_win

            n = _next_id()
            qb = f"%q_b_{n}"
            q5 = f"%q_5d_{n}"
            k_hist = f"%k_hist_{n}"
            v_hist = f"%v_hist_{n}"
            scale_ssa = f"%scale_{n}"
            init_5d = f"%attn_init_{n}"
            out_5d = f"%attn_5d_{n}"
            out_4d = f"%attn_4d_{n}"
            q_dim_tok = "1" if q_is_static_1 else "?"
            q_out_sz = "1" if q_is_static_1 else "%q_len"
            q5_ty = f"tensor<1x{kv_heads}x{group_size}x{q_dim_tok}x{head_dim}x{dt}>"
            kv_slice_ty = f"tensor<1x{kv_heads}x?x{head_dim}x{dt}>"

            out_body.extend(
                [
                    f'    {qb} = "torch_c.to_builtin_tensor"({q_ssa}) : ({q_vty}) -> {q_bty}',
                    f"    {q5} = tensor.expand_shape {qb} [[0], [1, 2], [3], [4]] output_shape [1, {kv_heads}, {group_size}, {q_out_sz}, {head_dim}] : {q_bty} into {q5_ty}",
                ]
            )

            if q_is_static_1:
                # Single-token decode: static M=1 + lightweight zero-filled mask (no causal index loop,
                # and satisfies LLVMGPU OnlineAttention padding on CUDA & ROCm!)
                hlen_ssa = "%total_len"
                if kv_is_ring:
                    c_cap = f"%attn_cap_{n}"
                    hlen_ssa = f"%attn_hlen_{n}"
                    out_body.extend(
                        [
                            f"    {c_cap} = arith.constant {kv_cap} : index",
                            f"    {hlen_ssa} = arith.minui %total_len, {c_cap} : index",
                            f"    {k_hist} = tensor.extract_slice {kv_ssa}[0, 0, 0, 0, 0] [1, 1, {kv_heads}, {hlen_ssa}, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                            f"    {v_hist} = tensor.extract_slice {kv_ssa}[1, 0, 0, 0, 0] [1, 1, {kv_heads}, {hlen_ssa}, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                        ]
                    )
                elif attn_win is not None:
                    c_win = f"%attn_win_{n}"
                    hlen_ssa = f"%attn_hlen_{n}"
                    hoff = f"%attn_hoff_{n}"
                    out_body.extend(
                        [
                            f"    {c_win} = arith.constant {attn_win} : index",
                            f"    {hlen_ssa} = arith.minui %total_len, {c_win} : index",
                            f"    {hoff} = arith.subi %total_len, {hlen_ssa} : index",
                            f"    {k_hist} = tensor.extract_slice {kv_ssa}[0, 0, 0, {hoff}, 0] [1, 1, {kv_heads}, {hlen_ssa}, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                            f"    {v_hist} = tensor.extract_slice {kv_ssa}[1, 0, 0, {hoff}, 0] [1, 1, {kv_heads}, {hlen_ssa}, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                        ]
                    )
                else:
                    out_body.extend(
                        [
                            f"    {k_hist} = tensor.extract_slice {kv_ssa}[0, 0, 0, 0, 0] [1, 1, {kv_heads}, %total_len, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                            f"    {v_hist} = tensor.extract_slice {kv_ssa}[1, 0, 0, 0, 0] [1, 1, {kv_heads}, %total_len, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                        ]
                    )

                zmask_e = f"%dec_zme_{n}"
                zmask = f"%dec_zm_{n}"
                zmask_ty = f"tensor<1x1x1x1x?x{dt}>"
                out_body.extend(
                    [
                        f"    {zmask_e} = tensor.empty({hlen_ssa}) : {zmask_ty}",
                        f"    {zmask} = linalg.fill ins(%zero_mask_val : {dt}) outs({zmask_e} : {zmask_ty}) -> {zmask_ty}",
                        f"    {scale_ssa} = arith.constant {scale_val:.9e} : {dt}",
                        f"    {init_5d} = tensor.empty() : {q5_ty}",
                        f"    {out_5d} = iree_linalg_ext.attention <{{",
                        "      indexing_maps = [",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, g, m, k1)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, k2, k1)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, k2, n)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> ()>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, 0, 0, m, k2)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, g, m, n)>",
                        "      ]",
                        f"    }}> ins({q5}, {k_hist}, {v_hist}, {scale_ssa}, {zmask} : {q5_ty}, {kv_slice_ty}, {kv_slice_ty}, {dt}, {zmask_ty}) outs({init_5d} : {q5_ty}) {{",
                        "    ^bb0(%score: f32):",
                        "      iree_linalg_ext.yield %score : f32",
                        f"    }} -> {q5_ty}",
                    ]
                )
            else:
                # Dynamic prefill attention (dense causal, shared-KV sliding window, or O(w) ring)
                mask_ssa = "%causal_mask"
                if kv_ssa in ring_prefill_active:
                    k_act, v_act, prev_len_ssa, act_len_ssa, act_ty = ring_prefill_active[kv_ssa]
                    k_hist = k_act
                    v_hist = v_act
                    kv_slice_ty = act_ty
                    w_val = attn_win if attn_win is not None else kv_cap
                    mask_ssa = f"%sw_mask_{n}"
                    out_body.extend(
                        [
                            f"    %c_sw_{n} = arith.constant {w_val} : index",
                            f"    %sw_me_{n} = tensor.empty(%q_len, {act_len_ssa}) : tensor<1x1x1x?x?x{dt}>",
                            f"    {mask_ssa} = linalg.generic {{",
                            "      indexing_maps = [affine_map<(b, h, g, m, n) -> (b, h, g, m, n)>],",
                            '      iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]',
                            f"    }} outs(%sw_me_{n} : tensor<1x1x1x?x?x{dt}>) {{",
                            f"    ^bb0(%oe: {dt}):",
                            "      %mi = linalg.index 3 : index",
                            "      %ni = linalg.index 4 : index",
                            f"      %qpos = arith.addi {prev_len_ssa}, %mi : index",
                            "      %le = arith.cmpi ule, %ni, %qpos : index",
                            f"      %ub = arith.addi %ni, %c_sw_{n} : index",
                            "      %gt = arith.cmpi ult, %qpos, %ub : index",
                            "      %ok = arith.andi %le, %gt : i1",
                            f"      %sv = arith.select %ok, %zero_mask_val, %neginf_mask_val : {dt}",
                            f"      linalg.yield %sv : {dt}",
                            f"    }} -> tensor<1x1x1x?x?x{dt}>",
                        ]
                    )
                else:
                    out_body.extend(
                        [
                            f"    {k_hist} = tensor.extract_slice {kv_ssa}[0, 0, 0, 0, 0] [1, 1, {kv_heads}, %total_len, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                            f"    {v_hist} = tensor.extract_slice {kv_ssa}[1, 0, 0, 0, 0] [1, 1, {kv_heads}, %total_len, {head_dim}] [1, 1, 1, 1, 1] : {kv_bty} to {kv_slice_ty}",
                        ]
                    )
                    if attn_win is not None:
                        mask_ssa = f"%sw_mask_{n}"
                        out_body.extend(
                            [
                                f"    %c_sw_{n} = arith.constant {attn_win} : index",
                                f"    %sw_me_{n} = tensor.empty(%q_len, %total_len) : tensor<1x1x1x?x?x{dt}>",
                                f"    {mask_ssa} = linalg.generic {{",
                                "      indexing_maps = [affine_map<(b, h, g, m, n) -> (b, h, g, m, n)>],",
                                '      iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]',
                                f"    }} outs(%sw_me_{n} : tensor<1x1x1x?x?x{dt}>) {{",
                                f"    ^bb0(%oe: {dt}):",
                                "      %mi = linalg.index 3 : index",
                                "      %ni = linalg.index 4 : index",
                                "      %qpos = arith.addi %start_pos, %mi : index",
                                "      %le = arith.cmpi ule, %ni, %qpos : index",
                                f"      %ub = arith.addi %ni, %c_sw_{n} : index",
                                "      %gt = arith.cmpi ult, %qpos, %ub : index",
                                "      %ok = arith.andi %le, %gt : i1",
                                f"      %sv = arith.select %ok, %zero_mask_val, %neginf_mask_val : {dt}",
                                f"      linalg.yield %sv : {dt}",
                                f"    }} -> tensor<1x1x1x?x?x{dt}>",
                            ]
                        )

                out_body.extend(
                    [
                        f"    {scale_ssa} = arith.constant {scale_val:.9e} : {dt}",
                        f"    {init_5d} = tensor.empty(%q_len) : {q5_ty}",
                        f"    {out_5d} = iree_linalg_ext.attention <{{",
                        "      indexing_maps = [",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, g, m, k1)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, k2, k1)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, k2, n)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> ()>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, 0, 0, m, k2)>,",
                        "        affine_map<(b, h, g, m, n, k1, k2) -> (b, h, g, m, n)>",
                        "      ]",
                        f"    }}> ins({q5}, {k_hist}, {v_hist}, {scale_ssa}, {mask_ssa} : {q5_ty}, {kv_slice_ty}, {kv_slice_ty}, {dt}, tensor<1x1x1x?x?x{dt}>) outs({init_5d} : {q5_ty}) {{",
                        "    ^bb0(%score: f32):",
                        "      iree_linalg_ext.yield %score : f32",
                        f"    }} -> {q5_ty}",
                    ]
                )

            out_body.extend(
                [
                    f"    {out_4d} = tensor.collapse_shape {out_5d} [[0], [1, 2], [3], [4]] : {q5_ty} into {q_bty}",
                    f'    {out_ssa} = "torch_c.from_builtin_tensor"({out_4d}) : ({q_bty}) -> {out_vty}',
                ]
            )
            continue

        # 7a. llm.causal_conv1d -> streaming concat(conv_state, x) + depthwise conv1d + tail slice
        ccm = _CAUSAL_CONV1D_RE.match(raw_line)
        if ccm:
            (
                out_ssa,
                st_next_ssa,
                x_ssa,
                st_in_ssa,
                w_ssa,
                w_vty,
                _off_ssa,
                x_vty,
                cs_ty,
                _off_ty,
                out_vty,
                _cs_out_ty,
            ) = ccm.groups()
            x_ssa = _remap_tok(x_ssa)
            w_ssa = _remap_tok(w_ssa)
            st_in_ssa = _remap_tok(st_in_ssa)
            cs_bty, kernel, channels, dt = _conv_state_to_builtin(cs_ty)
            _, x_dims, _ = _vtensor_to_builtin(x_vty)
            cat_len = str(kernel) if (len(x_dims) >= 3 and x_dims[2] == "1") else "?"
            st_vty = f"!torch.vtensor<[1,{channels},{kernel - 1}],{dt}>"
            cat_vty = f"!torch.vtensor<[1,{channels},{cat_len}],{dt}>"
            n = _next_id()
            out_body.extend(
                [
                    f'    %cc_st_{n} = "torch_c.from_builtin_tensor"({st_in_ssa}) : ({cs_bty}) -> {st_vty}',
                    f'    %cc_list_{n} = "torch.prim.ListConstruct"(%cc_st_{n}, {x_ssa}) : ({st_vty}, {x_vty}) -> !torch.list<vtensor>',
                    f'    %cc_c0_{n} = "torch.constant.int"() <{{value = 0 : i64}}> : () -> !torch.int',
                    f'    %cc_c1_{n} = "torch.constant.int"() <{{value = 1 : i64}}> : () -> !torch.int',
                    f'    %cc_c2_{n} = "torch.constant.int"() <{{value = 2 : i64}}> : () -> !torch.int',
                    f'    %cc_cneg_{n} = "torch.constant.int"() <{{value = {-(kernel - 1)} : i64}}> : () -> !torch.int',
                    f'    %cc_grp_{n} = "torch.constant.int"() <{{value = {channels} : i64}}> : () -> !torch.int',
                    f'    %cc_none_{n} = "torch.constant.none"() : () -> !torch.none',
                    f'    %cc_cat_{n} = "torch.aten.cat"(%cc_list_{n}, %cc_c2_{n}) : (!torch.list<vtensor>, !torch.int) -> {cat_vty}',
                    f'    %cc_stride_{n} = "torch.prim.ListConstruct"(%cc_c1_{n}) : (!torch.int) -> !torch.list<int>',
                    f'    %cc_pad_{n} = "torch.prim.ListConstruct"(%cc_c0_{n}) : (!torch.int) -> !torch.list<int>',
                    f'    %cc_dil_{n} = "torch.prim.ListConstruct"(%cc_c1_{n}) : (!torch.int) -> !torch.list<int>',
                    f'    {out_ssa} = "torch.aten.conv1d"(%cc_cat_{n}, {w_ssa}, %cc_none_{n}, %cc_stride_{n}, %cc_pad_{n}, %cc_dil_{n}, %cc_grp_{n}) : ({cat_vty}, {w_vty}, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int) -> {out_vty}',
                    f'    %cc_next_vt_{n} = "torch.aten.slice.Tensor"(%cc_cat_{n}, %cc_c2_{n}, %cc_cneg_{n}, %cc_none_{n}, %cc_c1_{n}) : ({cat_vty}, !torch.int, !torch.int, !torch.none, !torch.int) -> {st_vty}',
                    f'    {st_next_ssa} = "torch_c.to_builtin_tensor"(%cc_next_vt_{n}) : ({st_vty}) -> {cs_bty}',
                ]
            )
            continue

        # 7a2. llm.gdn_chunk / llm.gdn_recurrent -> call shared pure-Linalg + scf.for GDN helper
        gm = _GDN_OP_RE.match(raw_line)
        if gm:
            (
                out_ssa,
                st_next_ssa,
                _gdn_kind,
                in_args_str,
                st_in_ssa,
                _off_ssa,
                props_str,
                in_tys_str,
                out_vty,
                rs_ty,
            ) = gm.groups()
            in_ssas = [_remap_tok(x.strip()) for x in in_args_str.split(",")]
            st_in_ssa = _remap_tok(st_in_ssa)
            all_in_tys = _split_top_level_types(in_tys_str)
            if all_in_tys and all_in_tys[0].startswith("(") and all_in_tys[0].endswith(")"):
                variadic_tys = _split_top_level_types(all_in_tys[0][1:-1])
                all_in_tys = variadic_tys + all_in_tys[1:]

            st_bty, rec_mode, st_dims, st_dt = _recurrent_state_to_builtin(rs_ty)
            if len(in_ssas) == 1 and rec_mode == "linear_attn":
                # Simple cumsum / additive prefix accumulator lowered to Linalg/scf.for
                x_vty = all_in_tys[0]
                x_bty, x_dims, x_dt = _vtensor_to_builtin(x_vty)
                out_bty, _, _ = _vtensor_to_builtin(out_vty)
                feat_str = "x".join(str(d) for d in st_dims)
                step_ty = f"tensor<1x{feat_str}x{x_dt}>"
                n = _next_id()
                xb = f"%cs_x_{n}"
                seq_s = f"%cs_seq_{n}"
                init_s = f"%cs_init_{n}"
                out_body.append(f'    {xb} = "torch_c.to_builtin_tensor"({in_ssas[0]}) : ({x_vty}) -> {x_bty}')
                if len(x_dims) >= 2 and x_dims[1] == "1":
                    out_body.append(f"    {seq_s} = arith.constant 1 : index")
                    out_body.append(f"    {init_s} = tensor.empty() : {out_bty}")
                else:
                    out_body.append(f"    %cs_c1_{n} = arith.constant 1 : index")
                    out_body.append(f"    {seq_s} = tensor.dim {xb}, %cs_c1_{n} : {x_bty}")
                    out_body.append(f"    {init_s} = tensor.empty({seq_s}) : {out_bty}")
                rank_step = 1 + len(st_dims)
                idx_vars = ", ".join(f"d{k}" for k in range(rank_step))
                iter_p = ", ".join('"parallel"' for _ in range(rank_step))
                amap = f"affine_map<({idx_vars}) -> ({idx_vars})>"
                z_offs = ", ".join(["0"] * len(st_dims))
                sz_tail = ", ".join(str(d) for d in st_dims)
                st_ones = ", ".join(["1"] * (2 + len(st_dims)))
                out_body.extend(
                    [
                        f"    %cs_c0_{n} = arith.constant 0 : index",
                        f"    %cs_step_{n} = arith.constant 1 : index",
                        f"    {st_next_ssa}, %cs_out_b_{n} = scf.for %cs_t_{n} = %cs_c0_{n} to {seq_s} step %cs_step_{n} iter_args(%cs_st = {st_in_ssa}, %cs_acc = {init_s}) -> ({st_bty}, {out_bty}) {{",
                        f"      %cs_xt_{n} = tensor.extract_slice {xb}[0, %cs_t_{n}, {z_offs}] [1, 1, {sz_tail}] [{st_ones}] : {x_bty} to {step_ty}",
                        f"      %cs_ne_{n} = tensor.empty() : {st_bty}",
                        f"      %cs_ns_{n} = linalg.generic {{",
                        f"        indexing_maps = [{amap}, {amap}, {amap}],",
                        f"        iterator_types = [{iter_p}]",
                        f"      }} ins(%cs_st, %cs_xt_{n} : {st_bty}, {step_ty}) outs(%cs_ne_{n} : {st_bty}) {{",
                        f"      ^bb0(%a: {st_dt}, %b: {x_dt}, %o: {st_dt}):",
                        f"        %s = arith.addf %a, %b : {st_dt}",
                        f"        linalg.yield %s : {st_dt}",
                        f"      }} -> {st_bty}",
                        f"      %cs_na_{n} = tensor.insert_slice %cs_ns_{n} into %cs_acc[0, %cs_t_{n}, {z_offs}] [1, 1, {sz_tail}] [{st_ones}] : {st_bty} into {out_bty}",
                        f"      scf.yield %cs_ns_{n}, %cs_na_{n} : {st_bty}, {out_bty}",
                        "    }",
                        f'    {out_ssa} = "torch_c.from_builtin_tensor"(%cs_out_b_{n}) : ({out_bty}) -> {out_vty}',
                    ]
                )
                continue

            # First 5 inputs: (q, k, v, g, beta)
            q_vty, k_vty, v_vty, g_vty, b_vty = all_in_tys[:5]
            q_bty, q_dims, in_dt = _vtensor_to_builtin(q_vty)
            k_bty, k_dims, _ = _vtensor_to_builtin(k_vty)
            v_bty, v_dims, _ = _vtensor_to_builtin(v_vty)
            g_bty, _, _ = _vtensor_to_builtin(g_vty)
            b_bty, _, _ = _vtensor_to_builtin(b_vty)
            out_bty, _, _ = _vtensor_to_builtin(out_vty)

            hk, dk = int(k_dims[2]), int(k_dims[3])
            hv, dv = int(v_dims[2]), int(v_dims[3])
            props = props_str or ""
            use_l2 = "use_qk_l2norm = false" not in props
            eps_m = re.search(r"eps\s*=\s*([0-9.eE+-]+)", props)
            eps_val = float(eps_m.group(1)) if eps_m else 1e-6

            gdn_is_m1 = len(q_dims) >= 2 and q_dims[1] == "1"
            if gdn_is_m1:
                fn_name = f"__gdn_step_m1_{hk}_{hv}_{dk}_{dv}_{in_dt}_{'l2' if use_l2 else 'raw'}"
                if helper_funcs is not None and fn_name not in helper_funcs:
                    helper_funcs[fn_name] = _build_gdn_m1_helper_mlir(
                        fn_name,
                        hk=hk,
                        hv=hv,
                        dk=dk,
                        dv=dv,
                        in_dt=in_dt,
                        use_l2norm=use_l2,
                        eps=eps_val,
                    )
            else:
                fn_name = f"__gdn_step_{hk}_{hv}_{dk}_{dv}_{in_dt}_{'l2' if use_l2 else 'raw'}"
                if helper_funcs is not None and fn_name not in helper_funcs:
                    helper_funcs[fn_name] = _build_gdn_helper_mlir(
                        fn_name,
                        hk=hk,
                        hv=hv,
                        dk=dk,
                        dv=dv,
                        in_dt=in_dt,
                        use_l2norm=use_l2,
                        eps=eps_val,
                    )

            n = _next_id()
            qb, kb, vb, gb, bb = (f"%gdn_q_{n}", f"%gdn_k_{n}", f"%gdn_v_{n}", f"%gdn_g_{n}", f"%gdn_b_{n}")
            out_b = f"%gdn_out_b_{n}"
            out_body.extend(
                [
                    f'    {qb} = "torch_c.to_builtin_tensor"({in_ssas[0]}) : ({q_vty}) -> {q_bty}',
                    f'    {kb} = "torch_c.to_builtin_tensor"({in_ssas[1]}) : ({k_vty}) -> {k_bty}',
                    f'    {vb} = "torch_c.to_builtin_tensor"({in_ssas[2]}) : ({v_vty}) -> {v_bty}',
                    f'    {gb} = "torch_c.to_builtin_tensor"({in_ssas[3]}) : ({g_vty}) -> {g_bty}',
                    f'    {bb} = "torch_c.to_builtin_tensor"({in_ssas[4]}) : ({b_vty}) -> {b_bty}',
                ]
            )
            if gdn_is_m1:
                out_body.append(
                    f"    {out_b}, {st_next_ssa} = func.call @{fn_name}({qb}, {kb}, {vb}, {gb}, {bb}, {st_in_ssa}) : ({q_bty}, {k_bty}, {v_bty}, {g_bty}, {b_bty}, {st_bty}) -> ({out_bty}, {st_bty})"
                )
            else:
                q_dyn_ty = f"tensor<1x?x{hk}x{dk}x{in_dt}>"
                k_dyn_ty = f"tensor<1x?x{hk}x{dk}x{in_dt}>"
                v_dyn_ty = f"tensor<1x?x{hv}x{dv}x{in_dt}>"
                g_dyn_ty = f"tensor<1x?x{hv}xf32>"
                b_dyn_ty = f"tensor<1x?x{hv}x{in_dt}>"
                out_dyn_ty = f"tensor<1x?x{hv}x{dv}x{in_dt}>"
                if q_bty != q_dyn_ty:
                    out_body.extend(
                        [
                            f"    %gdn_qd_{n} = tensor.cast {qb} : {q_bty} to {q_dyn_ty}",
                            f"    %gdn_kd_{n} = tensor.cast {kb} : {k_bty} to {k_dyn_ty}",
                            f"    %gdn_vd_{n} = tensor.cast {vb} : {v_bty} to {v_dyn_ty}",
                            f"    %gdn_gd_{n} = tensor.cast {gb} : {g_bty} to {g_dyn_ty}",
                            f"    %gdn_bd_{n} = tensor.cast {bb} : {b_bty} to {b_dyn_ty}",
                            f"    %gdn_od_{n}, {st_next_ssa} = func.call @{fn_name}(%gdn_qd_{n}, %gdn_kd_{n}, %gdn_vd_{n}, %gdn_gd_{n}, %gdn_bd_{n}, {st_in_ssa}) : ({q_dyn_ty}, {k_dyn_ty}, {v_dyn_ty}, {g_dyn_ty}, {b_dyn_ty}, {st_bty}) -> ({out_dyn_ty}, {st_bty})",
                            f"    {out_b} = tensor.cast %gdn_od_{n} : {out_dyn_ty} to {out_bty}",
                        ]
                    )
                else:
                    out_body.append(
                        f"    {out_b}, {st_next_ssa} = func.call @{fn_name}({qb}, {kb}, {vb}, {gb}, {bb}, {st_in_ssa}) : ({q_bty}, {k_bty}, {v_bty}, {g_bty}, {b_bty}, {st_bty}) -> ({out_bty}, {st_bty})"
                    )
            out_body.append(
                f'    {out_ssa} = "torch_c.from_builtin_tensor"({out_b}) : ({out_bty}) -> {out_vty}'
            )
            continue

        # 7a3. llm.recurrent_scan -> scf.for lowering of nested ^bb0 step body
        rsm = _RECURRENT_SCAN_RE.match(raw_line)
        if rsm:
            (
                out_ssa,
                st_next_ssa,
                scan_args_str,
                st_in_ssa,
                _off_ssa,
                props_str,
                in_tys_str,
                out_vty,
                rs_ty,
                has_brace,
            ) = rsm.groups()
            if not has_brace:
                raise ValueError(
                    "IREE lowering of `llm.recurrent_scan` requires an attached step body region."
                )
            scan_ssas = [_remap_tok(x.strip()) for x in scan_args_str.split(",")]
            st_in_ssa = _remap_tok(st_in_ssa)
            all_in_tys = _split_top_level_types(in_tys_str)
            if all_in_tys and all_in_tys[0].startswith("(") and all_in_tys[0].endswith(")"):
                scan_vtys = _split_top_level_types(all_in_tys[0][1:-1])
            else:
                scan_vtys = all_in_tys[: len(scan_ssas)]
            props = props_str or ""
            sdim_m = re.search(r"scan_dim\s*=\s*(\d+)", props)
            scan_dim = int(sdim_m.group(1)) if sdim_m else 1

            # Collect region lines up to matching `}`
            reg_lines: list[str] = []
            r_depth = 1
            while line_idx < num_body_lines and r_depth > 0:
                rl = body_lines[line_idx]
                line_idx += 1
                in_q = False
                for ch in rl:
                    if ch == '"':
                        in_q = not in_q
                    elif not in_q:
                        if ch == "{":
                            r_depth += 1
                        elif ch == "}":
                            r_depth -= 1
                if r_depth > 0:
                    reg_lines.append(rl)

            bb_m = _BB0_ARGS_RE.match(reg_lines[0])
            if not bb_m:
                raise ValueError(f"Expected ^bb0(...) header in llm.recurrent_scan, got {reg_lines[0]!r}")
            bb_decls = _split_top_level_types(bb_m.group(1))
            bb_args = [tuple(x.strip() for x in d.split(":", 1)) for d in bb_decls]
            carry_arg_ssa, carry_vty = bb_args[0]
            row_args = bb_args[1:]

            st_bty, _, _, _ = _recurrent_state_to_builtin(rs_ty)
            out_bty, out_dims, _ = _vtensor_to_builtin(out_vty)
            n = _next_id()

            stream_btys: list[tuple[str, str, list[str]]] = []
            for s_idx, (s_ssa, s_vty) in enumerate(zip(scan_ssas, scan_vtys)):
                sb_ty, s_dims, _ = _vtensor_to_builtin(s_vty)
                sb_ssa = f"%rs_in_{n}_{s_idx}"
                out_body.append(
                    f'    {sb_ssa} = "torch_c.to_builtin_tensor"({s_ssa}) : ({s_vty}) -> {sb_ty}'
                )
                stream_btys.append((sb_ssa, sb_ty, s_dims))

            s0_ssa, s0_ty, s0_dims = stream_btys[0]
            scan_len_ssa = f"%rs_len_{n}"
            if scan_dim < len(s0_dims) and s0_dims[scan_dim] != "?":
                out_body.append(
                    f"    {scan_len_ssa} = arith.constant {int(s0_dims[scan_dim])} : index"
                )
            else:
                out_body.append(f"    %rs_ax_{n} = arith.constant {scan_dim} : index")
                out_body.append(
                    f"    {scan_len_ssa} = tensor.dim {s0_ssa}, %rs_ax_{n} : {s0_ty}"
                )

            out_init_ssa = f"%rs_init_{n}"
            dyn_args = ", ".join([scan_len_ssa] * out_dims.count("?"))
            out_body.append(
                f"    {out_init_ssa} = tensor.empty({dyn_args}) : {out_bty}"
            )
            out_body.append(
                f"    {st_next_ssa}, %rs_out_b_{n} = scf.for %rs_t_{n} = %c0 to {scan_len_ssa} step %c1 "
                f"iter_args(%rs_st_{n} = {st_in_ssa}, %rs_acc_{n} = {out_init_ssa}) -> ({st_bty}, {out_bty}) {{"
            )
            out_body.append(
                f'      {carry_arg_ssa} = "torch_c.from_builtin_tensor"(%rs_st_{n}) : ({st_bty}) -> {carry_vty}'
            )
            for r_idx, ((sb_ssa, sb_ty, s_dims), (r_arg_ssa, r_vty)) in enumerate(
                zip(stream_btys, row_args)
            ):
                r_bty, _, _ = _vtensor_to_builtin(r_vty)
                offs = ["0"] * len(s_dims)
                offs[scan_dim] = f"%rs_t_{n}"
                szs = [d if d != "?" else "1" for d in s_dims]
                szs[scan_dim] = "1"
                ones = ["1"] * len(s_dims)
                out_body.append(
                    f"      %rs_rb_{n}_{r_idx} = tensor.extract_slice {sb_ssa}[{', '.join(offs)}] "
                    f"[{', '.join(szs)}] [{', '.join(ones)}] : {sb_ty} to {r_bty}"
                )
                out_body.append(
                    f'      {r_arg_ssa} = "torch_c.from_builtin_tensor"(%rs_rb_{n}_{r_idx}) : ({r_bty}) -> {r_vty}'
                )

            for rl in reg_lines[1:]:
                r_strip = rl.strip()
                if not r_strip:
                    continue
                ym_inner = _YIELD_RE.match(rl)
                if ym_inner:
                    y_vals = [_remap_tok(x.strip()) for x in ym_inner.group(1).split(",")]
                    y_vtys = _split_top_level_types(ym_inner.group(2))
                    yc_vty, yo_vty = y_vtys[0], y_vtys[1]
                    yo_bty, _, _ = _vtensor_to_builtin(yo_vty)
                    o_offs = ["0"] * len(out_dims)
                    o_offs[scan_dim] = f"%rs_t_{n}"
                    o_szs = [d if d != "?" else "1" for d in out_dims]
                    o_szs[scan_dim] = "1"
                    o_ones = ["1"] * len(out_dims)
                    out_body.extend(
                        [
                            f'      %rs_nc_{n} = "torch_c.to_builtin_tensor"({y_vals[0]}) : ({yc_vty}) -> {st_bty}',
                            f'      %rs_yo_{n} = "torch_c.to_builtin_tensor"({y_vals[1]}) : ({yo_vty}) -> {yo_bty}',
                            f"      %rs_nacc_{n} = tensor.insert_slice %rs_yo_{n} into %rs_acc_{n}[{', '.join(o_offs)}] "
                            f"[{', '.join(o_szs)}] [{', '.join(o_ones)}] : {yo_bty} into {out_bty}",
                            f"      scf.yield %rs_nc_{n}, %rs_nacc_{n} : {st_bty}, {out_bty}",
                        ]
                    )
                else:
                    out_body.append(f"      {_remap_line(r_strip)}")

            out_body.append("    }")
            out_body.append(
                f'    {out_ssa} = "torch_c.from_builtin_tensor"(%rs_out_b_{n}) : ({out_bty}) -> {out_vty}'
            )
            continue

        # 7b. llm.token_select -> index_select valid/final tokens per packed sequence
        tsm = _TOKEN_SELECT_RE.match(raw_line)
        if tsm:
            (
                out_ssa,
                hidden_ssa,
                idx_ssa,
                props_a,
                props_b,
                hidden_vty,
                idx_vty,
                out_vty,
            ) = tsm.groups()
            hidden_ssa = _remap_tok(hidden_ssa)
            idx_ssa = _remap_tok(idx_ssa)
            props = props_a or props_b or ""
            mode_m = re.search(r'mode\s*=\s*"([^"]+)"', props)
            mode = mode_m.group(1) if mode_m else "last_per_request"
            _, idx_dims, idx_bdt = _vtensor_to_builtin(idx_vty)
            idx_shape_str = ",".join(idx_dims)
            idx_i64_vty = f"!torch.vtensor<[{idx_shape_str}],si64>"
            n = _next_id()
            c0_ssa = f"%ts_c0_{n}"
            c1_ssa = f"%ts_c1_{n}"
            out_body.append(f'    {c0_ssa} = "torch.constant.int"() <{{value = 0 : i64}}> : () -> !torch.int')
            if mode == "last_per_request":
                none_ssa = f"%ts_none_{n}"
                ends_ssa = f"%ts_ends_{n}"
                last_raw_ssa = f"%ts_last_raw_{n}"
                out_body.extend(
                    [
                        f'    {c1_ssa} = "torch.constant.int"() <{{value = 1 : i64}}> : () -> !torch.int',
                        f'    {none_ssa} = "torch.constant.none"() : () -> !torch.none',
                        f'    {ends_ssa} = "torch.aten.slice.Tensor"({idx_ssa}, {c0_ssa}, {c1_ssa}, {none_ssa}, {c1_ssa}) : ({idx_vty}, !torch.int, !torch.int, !torch.none, !torch.int) -> {idx_vty}',
                        f'    {last_raw_ssa} = "torch.aten.sub.Scalar"({ends_ssa}, {c1_ssa}, {c1_ssa}) : ({idx_vty}, !torch.int, !torch.int) -> {idx_vty}',
                    ]
                )
                sel_idx_ssa = last_raw_ssa
            else:
                sel_idx_ssa = idx_ssa

            if idx_bdt != "i64":
                dt_i64 = f"%ts_dt64_{n}"
                f_ssa = f"%ts_f_{n}"
                none2_ssa = f"%ts_none2_{n}"
                idx64_ssa = f"%ts_idx64_{n}"
                out_body.extend(
                    [
                        f'    {dt_i64} = "torch.constant.int"() <{{value = 4 : i64}}> : () -> !torch.int',
                        f'    {f_ssa} = "torch.constant.bool"() <{{value = false}}> : () -> !torch.bool',
                        f'    {none2_ssa} = "torch.constant.none"() : () -> !torch.none',
                        f'    {idx64_ssa} = "torch.aten.to.dtype"({sel_idx_ssa}, {dt_i64}, {f_ssa}, {f_ssa}, {none2_ssa}) : ({idx_vty}, !torch.int, !torch.bool, !torch.bool, !torch.none) -> {idx_i64_vty}',
                    ]
                )
                sel_idx_ssa = idx64_ssa

            out_body.append(
                f'    {out_ssa} = "torch.aten.index_select"({hidden_ssa}, {c0_ssa}, {sel_idx_ssa}) : ({hidden_vty}, !torch.int, {idx_i64_vty}) -> {out_vty}'
            )
            continue

        # 8. llm.return -> convert any !torch.vtensor results to builtin tensors & return
        rm = _RETURN_RE.match(raw_line)
        if rm:
            ret_vals = [_remap_tok(x.strip()) for x in rm.group(1).split(",")]
            ret_tys_raw = _split_top_level_types(rm.group(2))
            converted_vals: list[str] = []
            for r_idx, r_val in enumerate(ret_vals):
                vinfo = res_vtensor_info[r_idx] if r_idx < len(res_vtensor_info) else None
                if vinfo is not None:
                    r_vty, r_bty = vinfo
                    actual_vty = ret_tys_raw[r_idx] if r_idx < len(ret_tys_raw) else r_vty
                    if r_idx == 0 and slice_last_token_logits and actual_vty != r_vty:
                        # If prefill lm_head produced [1, ?, vocab] or we slice the final hidden state:
                        # check if the immediately preceding line is `torch.aten.linear` producing `r_val`!
                        sliced_before_head = False
                        if out_body and f'{r_val} = "torch.aten.linear"(' in out_body[-1]:
                            lin_line = out_body[-1]
                            lin_m = re.match(
                                r'^\s*(%[\w$.-]+)\s*=\s*"torch\.aten\.linear"\((%[\w$.-]+),\s*(%[\w$.-]+),\s*(%[\w$.-]+)\)\s*:\s*\((!torch\.vtensor<\[1,\?,(\d+)\],([^>]+)>),\s*(!torch\.vtensor<[^>]+>),\s*([^)]+)\)\s*->\s*(!torch\.vtensor<[^>]+>)\s*$',
                                lin_line,
                            )
                            if lin_m:
                                (
                                    _l_out,
                                    h_in,
                                    w_in,
                                    b_in,
                                    h_vty,
                                    h_dim,
                                    h_dt,
                                    w_vty_l,
                                    b_ty_l,
                                    _l_res_vty,
                                ) = lin_m.groups()
                                h1_vty = f"!torch.vtensor<[1,1,{h_dim}],{h_dt}>"
                                out_body.pop()
                                out_body.extend(
                                    [
                                        '    %lt_d1 = "torch.constant.int"() <{value = 1 : i64}> : () -> !torch.int',
                                        '    %lt_m1 = "torch.constant.int"() <{value = -1 : i64}> : () -> !torch.int',
                                        '    %lt_s1 = "torch.constant.int"() <{value = 1 : i64}> : () -> !torch.int',
                                        '    %lt_none = "torch.constant.none"() : () -> !torch.none',
                                        f'    %lt_h = "torch.aten.slice.Tensor"({h_in}, %lt_d1, %lt_m1, %lt_none, %lt_s1) : ({h_vty}, !torch.int, !torch.int, !torch.none, !torch.int) -> {h1_vty}',
                                        f'    {r_val} = "torch.aten.linear"(%lt_h, {w_in}, {b_in}) : ({h1_vty}, {w_vty_l}, {b_ty_l}) -> {r_vty}',
                                    ]
                                )
                                sliced_before_head = True
                        if not sliced_before_head:
                            out_body.extend(
                                [
                                    '    %lt_d1 = "torch.constant.int"() <{value = 1 : i64}> : () -> !torch.int',
                                    '    %lt_m1 = "torch.constant.int"() <{value = -1 : i64}> : () -> !torch.int',
                                    '    %lt_s1 = "torch.constant.int"() <{value = 1 : i64}> : () -> !torch.int',
                                    '    %lt_none = "torch.constant.none"() : () -> !torch.none',
                                    f'    %lt_r = "torch.aten.slice.Tensor"({r_val}, %lt_d1, %lt_m1, %lt_none, %lt_s1) : ({actual_vty}, !torch.int, !torch.int, !torch.none, !torch.int) -> {r_vty}',
                                ]
                            )
                            r_val = "%lt_r"
                    out_b = f"%stage_out_b_{r_idx}"
                    out_body.append(
                        f'    {out_b} = "torch_c.to_builtin_tensor"({r_val}) : ({r_vty}) -> {r_bty}'
                    )
                    converted_vals.append(out_b)
                else:
                    converted_vals.append(r_val)
            final_vals = ", ".join(converted_vals)
            final_tys = ", ".join(func_results)
            out_body.append(f"    return {final_vals} : {final_tys}")
            continue

        # 9. Drop pure PyTorch export metadata assertion guards (0 results)
        if stripped.startswith('"torch.aten._assert_tensor_metadata"'):
            continue

        # 10. Inner torch.* operation -> preserve verbatim with remapped SSAs
        out_body.append(f"    {_remap_line(stripped)}")

    sig_args = ", ".join(func_args)
    sig_res = ", ".join(func_result_decls)
    header = f"  func.func @{stage_name}({sig_args}) -> ({sig_res}) {{"
    return "\n".join([header] + out_body + ["  }"])


def compile_iree_mlir_to_vmfb(
    iree_mlir: str,
    *,
    options: IREELoweringOptions | None = None,
) -> bytes:
    """Compiles IREE Input MLIR into a `.vmfb` flatbuffer executable."""
    import iree.compiler as ireec

    opts = options or IREELoweringOptions()
    extra = list(opts.extra_compile_args)
    if opts.opt_level and not any("--iree-opt-level" in a for a in extra):
        extra.append(f"--iree-opt-level={opts.opt_level}")
    if opts.enable_horizontal_contraction_fusion and not any(
        "--iree-dispatch-creation-enable-fuse-horizontal-contractions" in a for a in extra
    ):
        extra.append("--iree-dispatch-creation-enable-fuse-horizontal-contractions")

    if opts.target_backend == "llvm-cpu":
        if opts.target_cpu and not any("--iree-llvmcpu-target-cpu" in a for a in extra):
            extra.append(f"--iree-llvmcpu-target-cpu={opts.target_cpu}")
        if opts.enable_cpu_ukernels and not any(
            "--iree-llvmcpu-enable-ukernels" in a for a in extra
        ):
            extra.append("--iree-llvmcpu-enable-ukernels=all")
    elif opts.target_backend == "cuda" and opts.target_chip:
        if not any("--iree-cuda-target=" in a for a in extra):
            extra.append(f"--iree-cuda-target={opts.target_chip}")
    elif opts.target_backend == "rocm" and opts.target_chip:
        if not any("--iree-rocm-target=" in a for a in extra):
            extra.append(f"--iree-rocm-target={opts.target_chip}")
    elif opts.target_backend == "vulkan-spirv" and opts.target_chip:
        if not any("--iree-vulkan-target=" in a for a in extra):
            extra.append(f"--iree-vulkan-target={opts.target_chip}")

    if opts.target_backend in ("cuda", "rocm"):
        if opts.enable_default_tuning_specs and not any(
            "--iree-codegen-enable-default-tuning-specs" in a for a in extra
        ):
            extra.append("--iree-codegen-enable-default-tuning-specs")
        if opts.tuning_spec_path and not any(
            "--iree-codegen-tuning-spec-path=" in a for a in extra
        ):
            extra.append(f"--iree-codegen-tuning-spec-path={opts.tuning_spec_path}")
        if opts.prefetch_num_stages is not None and not any(
            "--iree-llvmgpu-prefetch-num-stages=" in a for a in extra
        ):
            extra.append(f"--iree-llvmgpu-prefetch-num-stages={opts.prefetch_num_stages}")
        if opts.enable_shared_memory_reuse and not any(
            "--iree-llvmgpu-enable-shared-memory-reuse" in a for a in extra
        ):
            extra.append("--iree-llvmgpu-enable-shared-memory-reuse")

    return ireec.compile_str(
        iree_mlir,
        target_backends=[opts.target_backend],
        input_type="auto",
        extra_args=extra,
    )


def lower_and_compile_to_iree(
    export_dir: str | Path,
    *,
    output_vmfb: str | Path | None = None,
    save_iree_mlir: bool = True,
    options: IREELoweringOptions | None = None,
) -> tuple[Path, Path | None]:
    """End-to-end helper: loads an `mlir-llm` export directory and compiles `<model>.vmfb`."""
    opts = options or IREELoweringOptions()
    exp = Path(export_dir)
    manifest = json.loads((exp / "llm_manifest.json").read_text(encoding="utf-8"))
    model_name = manifest["model_name"]
    llm_mlir = (exp / f"{model_name}.mlir").read_text(encoding="utf-8")
    weights_index = json.loads(
        (exp / manifest["weights_index"]).read_text(encoding="utf-8")
    )

    iree_mlir = lower_llm_mlir_to_iree(
        llm_mlir, manifest, weights_index, options=opts
    )
    iree_mlir_path: Path | None = None
    if save_iree_mlir:
        iree_mlir_path = exp / f"{model_name}.iree.mlir"
        iree_mlir_path.write_text(iree_mlir, encoding="utf-8")

    vmfb_bytes = compile_iree_mlir_to_vmfb(iree_mlir, options=opts)
    vmfb_path = (
        Path(output_vmfb)
        if output_vmfb is not None
        else (exp / f"{model_name}.{opts.target_backend}.vmfb")
    )
    vmfb_path.write_bytes(vmfb_bytes)
    return vmfb_path, iree_mlir_path
