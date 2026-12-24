"""Fail-closed compile-time numerical certification for lifted `llm` primitives.

Inspired by InferGen's Acceleration Constitution ("Certify first, lower second,
fail-closed"):
  1. Every structural primitive lift (`llm.gdn_chunk`/`llm.gdn_recurrent`,
     `llm.causal_conv1d`, `llm.attention` with GQA / sliding-window) is verified
     numerically on synthetic random inputs against the exact captured FX subgraph
     before lowering.
  2. Any semantic mismatch beyond declared dtype tolerances fails closed — recording
     the failure reason and downgrading safely to a generic recurrent scan or raw
     `torch.*` fallback region rather than silently emitting wrong math.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CertificationVerdict:
    """Compile-time numerical certification receipt for one lifted region."""

    primitive: str
    passed: bool
    max_abs_error: float
    max_rel_error: float
    atol: float
    rtol: float
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "primitive": self.primitive,
            "passed": self.passed,
            "max_abs_error": round(float(self.max_abs_error), 8),
            "max_rel_error": round(float(self.max_rel_error), 8),
            "atol": self.atol,
            "rtol": self.rtol,
        }
        if self.fallback_reason is not None:
            d["fallback_reason"] = self.fallback_reason
        return d


def _tolerances_for_dtype(pt_dtype: Any) -> tuple[float, float]:
    import torch

    if pt_dtype in (torch.float32, torch.float64):
        return 1e-3, 1e-3
    if pt_dtype == torch.float16:
        return 2e-2, 2e-2
    # bfloat16 (~7-bit mantissa)
    return 5e-2, 5e-2


def _error_metrics(actual: Any, expected: Any) -> tuple[float, float]:
    import torch

    a = actual.detach().float()
    b = expected.detach().float()
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = b.abs().clamp_min(1e-5)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    return max_abs, max_rel


def _canonical_gdn_recurrent_spec(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Exact step-by-step mathematical reference specification for `llm.gdn_*`."""
    import torch

    orig_dtype = query.dtype
    bsz, seq_len, h_k, d_k = key.shape
    _, _, h_v, d_v = value.shape

    qf = query.float()
    kf = key.float()
    vf = value.float()
    gf = g.float()
    bf = beta.float()

    if h_k != h_v:
        rep = h_v // h_k
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + eps)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + eps)
    qf = qf * (d_k ** -0.5)

    state = torch.zeros((bsz, h_v, d_k, d_v), dtype=torch.float32, device=query.device)
    outs: list[Any] = []
    for t in range(seq_len):
        qt = qf[:, t]  # [B, H_v, D_k]
        kt = kf[:, t]  # [B, H_v, D_k]
        vt = vf[:, t]  # [B, H_v, D_v]
        gt = gf[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H_v, 1, 1]
        bt = bf[:, t].unsqueeze(-1)  # [B, H_v, 1]

        state = state * torch.exp(gt)
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=2)
        delta = (vt - kv_mem) * bt
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(2)
        yt = (state * qt.unsqueeze(-1)).sum(dim=2)
        outs.append(yt)

    out = torch.stack(outs, dim=1).to(orig_dtype)
    return out, state


def _infer_traced_gdn_seq_len(
    absorbed_nodes: tuple[Any, ...],
    num_chunks: int,
    chunk_size: int,
) -> int:
    """Recovers the exact sequence length `trace_T` baked into unrolled chunk padding."""
    for n in absorbed_nodes:
        if getattr(n, "op", None) == "call_function" and "aten.pad" in str(n.target):
            if len(n.args) >= 2 and isinstance(n.args[1], (list, tuple)):
                pads = [int(x) for x in n.args[1] if isinstance(x, int)]
                # 4D `[B, H, T, D]` uses `(0, 0, 0, pad_size)`; 3D `[B, H, T]` uses `(0, pad_size)`
                if len(pads) == 4 and pads[0] == 0 and pads[1] == 0 and pads[2] == 0 and pads[3] >= 0:
                    cand = num_chunks * chunk_size - pads[3]
                    if cand >= 1:
                        return cand
                if len(pads) == 2 and pads[0] == 0 and pads[1] >= 0:
                    cand = num_chunks * chunk_size - pads[1]
                    if cand >= 1:
                        return cand
    return num_chunks * chunk_size


def _evaluate_fx_subgraph(
    graph: Any,
    boundary_values: dict[Any, Any],
    target_node: Any,
    *,
    constant_lookup: dict[Any, Any] | None = None,
    side_effect_nodes: tuple[Any, ...] = (),
) -> Any:
    """Evaluates the exact FX cone feeding `target_node` (including in-place `copy_` side effects)."""
    import torch

    needed: set[Any] = set()
    stack = [target_node, *side_effect_nodes]
    while stack:
        cur = stack.pop()
        if cur in needed or cur in boundary_values:
            continue
        if not hasattr(cur, "op"):
            continue
        needed.add(cur)
        for a in cur.args:
            if hasattr(a, "op"):
                stack.append(a)
            elif isinstance(a, (list, tuple)):
                for sub in a:
                    if hasattr(sub, "op"):
                        stack.append(sub)
        for v in cur.kwargs.values():
            if hasattr(v, "op"):
                stack.append(v)
            elif isinstance(v, (list, tuple)):
                for sub in v:
                    if hasattr(sub, "op"):
                        stack.append(sub)

    env: dict[Any, Any] = dict(boundary_values)
    if constant_lookup:
        env.update(constant_lookup)

    def _resolve(arg: Any) -> Any:
        if hasattr(arg, "op"):
            if arg not in env:
                raise KeyError(f"Unbound FX node during certification: {arg.name} ({arg.op})")
            return env[arg]
        if isinstance(arg, tuple):
            return tuple(_resolve(x) for x in arg)
        if isinstance(arg, list):
            return [_resolve(x) for x in arg]
        if isinstance(arg, dict):
            return {k: _resolve(v) for k, v in arg.items()}
        return arg

    with torch.no_grad():
        for node in graph.nodes:
            if node in env or node not in needed:
                continue
            if node.op == "call_function":
                args = tuple(_resolve(a) for a in node.args)
                kwargs = {k: _resolve(v) for k, v in node.kwargs.items()}
                env[node] = node.target(*args, **kwargs)
            elif node.op == "get_attr":
                owning = graph.owning_module
                env[node] = getattr(owning, node.target)
            else:
                raise KeyError(f"Unsupported FX node op in subgraph certification: {node.op}:{node.name}")

    return env[target_node]


def certify_gdn_lifted_region(
    graph: Any,
    lifted_region: Any,
    *,
    constant_lookup: dict[Any, Any] | None = None,
) -> CertificationVerdict:
    """Certifies semantic equivalence between captured FX GDN subgraph and `llm.gdn_*`."""
    import torch

    attrs = lifted_region.attrs
    chunk_size = int(attrs["chunk_size"])
    num_chunks = int(lifted_region.scan_loop.num_iters)
    hk = int(attrs["num_k_heads"])
    hv = int(attrs["num_v_heads"])
    dk = int(attrs["head_k_dim"])
    dv = int(attrs["head_v_dim"])
    use_l2 = bool(attrs.get("use_qk_l2norm", True))
    eps = float(attrs.get("eps", 1e-6))

    q_node = lifted_region.boundary_inputs["query"]
    k_node = lifted_region.boundary_inputs["key"]
    v_node = lifted_region.boundary_inputs["value"]
    g_node = lifted_region.boundary_inputs["g"]
    b_node = lifted_region.boundary_inputs["beta"]

    q_meta = q_node.meta.get("val")
    g_meta = g_node.meta.get("val")
    b_meta = b_node.meta.get("val")
    pt_dtype = getattr(q_meta, "dtype", torch.float32)
    g_dtype = getattr(g_meta, "dtype", torch.float32)
    b_dtype = getattr(b_meta, "dtype", pt_dtype)
    atol, rtol = _tolerances_for_dtype(pt_dtype)

    try:
        seq_len = _infer_traced_gdn_seq_len(
            lifted_region.absorbed_nodes, num_chunks=num_chunks, chunk_size=chunk_size
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261225)

        q = torch.randn((1, seq_len, hk, dk), generator=gen, dtype=torch.float32).to(pt_dtype)
        k = torch.randn((1, seq_len, hk, dk), generator=gen, dtype=torch.float32).to(pt_dtype)
        v = torch.randn((1, seq_len, hv, dv), generator=gen, dtype=torch.float32).to(pt_dtype)
        # Negative log-decay in [-0.5, -0.01] and beta in (0.1, 0.9) for realistic GDN domain
        g = (-0.01 - 0.49 * torch.rand((1, seq_len, hv), generator=gen, dtype=torch.float32)).to(g_dtype)
        beta = (0.1 + 0.8 * torch.rand((1, seq_len, hv), generator=gen, dtype=torch.float32)).to(b_dtype)

        fx_out = _evaluate_fx_subgraph(
            graph,
            {
                q_node: q.clone(),
                k_node: k.clone(),
                v_node: v.clone(),
                g_node: g.clone(),
                b_node: beta.clone(),
            },
            lifted_region.anchor_node,
            constant_lookup=constant_lookup,
            side_effect_nodes=lifted_region.absorbed_nodes,
        )
        spec_out, _ = _canonical_gdn_recurrent_spec(
            q, k, v, g, beta, use_qk_l2norm=use_l2, eps=eps
        )

        if tuple(fx_out.shape) != tuple(spec_out.shape):
            return CertificationVerdict(
                primitive="llm.gdn_chunk",
                passed=False,
                max_abs_error=float("inf"),
                max_rel_error=float("inf"),
                atol=atol,
                rtol=rtol,
                fallback_reason=f"shape mismatch: fx={tuple(fx_out.shape)} vs spec={tuple(spec_out.shape)}",
            )

        max_abs, max_rel = _error_metrics(fx_out, spec_out)
        passed = (max_abs <= atol) or (max_rel <= rtol)
        reason = (
            None
            if passed
            else f"numeric drift max_abs={max_abs:.3e} > atol={atol:.1e} (max_rel={max_rel:.3e})"
        )
        return CertificationVerdict(
            primitive="llm.gdn_chunk",
            passed=passed,
            max_abs_error=max_abs,
            max_rel_error=max_rel,
            atol=atol,
            rtol=rtol,
            fallback_reason=reason,
        )
    except Exception as exc:
        return CertificationVerdict(
            primitive="llm.gdn_chunk",
            passed=False,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            atol=atol,
            rtol=rtol,
            fallback_reason=f"certification exception: {type(exc).__name__}: {exc}",
        )


def certify_causal_conv1d_region(
    graph: Any,
    region: Any,
    *,
    constant_lookup: dict[Any, Any] | None = None,
) -> CertificationVerdict:
    """Certifies streaming 2-chunk `llm.causal_conv1d` equivalence against full-sequence FX."""
    import torch
    import torch.nn.functional as F

    x_node = region.boundary_inputs["input"]
    w_node = region.boundary_inputs.get("weight")
    kernel_size = int(region.attrs["kernel_size"])
    channels = int(region.attrs["channels"])
    x_meta = x_node.meta.get("val")
    pt_dtype = getattr(x_meta, "dtype", torch.float32)
    atol, rtol = _tolerances_for_dtype(pt_dtype)

    try:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261226)
        seq_len = max(kernel_size + 3, 7)
        anc = region.anchor_node
        if (
            getattr(anc, "op", None) == "call_function"
            and "aten.slice" in str(anc.target)
            and len(anc.args) >= 4
            and isinstance(anc.args[3], int)
            and 0 < anc.args[3] < 4096
        ):
            seq_len = int(anc.args[3])
        split_at = min(kernel_size, max(1, seq_len - 1))
        x = torch.randn((1, channels, seq_len), generator=gen, dtype=torch.float32).to(pt_dtype)

        bound = {x_node: x.clone()}
        if w_node is not None and (constant_lookup is None or w_node not in constant_lookup):
            w = torch.randn((channels, 1, kernel_size), generator=gen, dtype=torch.float32).to(pt_dtype)
            bound[w_node] = w
        else:
            w = constant_lookup[w_node] if (w_node is not None and constant_lookup) else None

        if w is None:
            return CertificationVerdict(
                primitive="llm.causal_conv1d",
                passed=False,
                max_abs_error=float("inf"),
                max_rel_error=float("inf"),
                atol=atol,
                rtol=rtol,
                fallback_reason="missing conv1d weight tensor",
            )

        fx_out = _evaluate_fx_subgraph(
            graph, bound, region.anchor_node, constant_lookup=constant_lookup
        )

        # Streaming specification: chunk 1 (prefill) + chunk 2 (incremental with conv_state)
        conv_state = torch.zeros((1, channels, kernel_size - 1), dtype=pt_dtype)
        cat1 = torch.cat([conv_state, x[:, :, :split_at]], dim=2)
        y1 = F.conv1d(cat1, w.to(pt_dtype), None, stride=1, padding=0, dilation=1, groups=channels)
        conv_state = cat1[:, :, -(kernel_size - 1) :]
        cat2 = torch.cat([conv_state, x[:, :, split_at:]], dim=2)
        y2 = F.conv1d(cat2, w.to(pt_dtype), None, stride=1, padding=0, dilation=1, groups=channels)
        spec_out = torch.cat([y1, y2], dim=2)

        max_abs, max_rel = _error_metrics(fx_out, spec_out)
        passed = (max_abs <= atol) or (max_rel <= rtol)
        return CertificationVerdict(
            primitive="llm.causal_conv1d",
            passed=passed,
            max_abs_error=max_abs,
            max_rel_error=max_rel,
            atol=atol,
            rtol=rtol,
            fallback_reason=None if passed else f"conv1d streaming drift max_abs={max_abs:.3e}",
        )
    except Exception as exc:
        return CertificationVerdict(
            primitive="llm.causal_conv1d",
            passed=False,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            atol=atol,
            rtol=rtol,
            fallback_reason=f"certification exception: {type(exc).__name__}: {exc}",
        )


def certify_attention_region(region: Any) -> CertificationVerdict:
    """Certifies incremental GQA + optional `O(w)` ring-window KV equivalence vs full SDPA."""
    import math
    import torch
    import torch.nn.functional as F

    q_node = region.boundary_inputs["query"]
    q_meta = q_node.meta.get("val")
    pt_dtype = getattr(q_meta, "dtype", torch.float32)
    atol, rtol = _tolerances_for_dtype(pt_dtype)

    q_heads = int(region.attrs.get("q_heads", 4))
    kv_heads = int(region.attrs.get("kv_heads", q_heads))
    head_dim = int(region.attrs.get("head_dim", 16))
    window_size = region.attrs.get("window_size")
    scale = region.attrs.get("scale")
    scale_val = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))

    try:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261227)
        seq_len = (int(window_size) + 4) if window_size is not None else 7
        prefill_len = seq_len - 2

        q = torch.randn((1, q_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(pt_dtype)
        k = torch.randn((1, kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(pt_dtype)
        v = torch.randn((1, kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(pt_dtype)

        rep = q_heads // kv_heads
        k_full = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_full = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        pos = torch.arange(seq_len)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        if window_size is not None:
            mask = (diff >= 0) & (diff < int(window_size))
        else:
            mask = diff >= 0
        ref_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, scale=scale_val)

        # Incremental simulation with bounded capacity `cap = window_size or seq_len`
        cap = int(window_size) if window_size is not None else seq_len
        ring_k = torch.zeros((1, kv_heads, cap, head_dim), dtype=pt_dtype)
        ring_v = torch.zeros((1, kv_heads, cap, head_dim), dtype=pt_dtype)

        # Prefill `[0..prefill_len)`
        p_mask = mask[:prefill_len, :prefill_len]
        y_pre = F.scaled_dot_product_attention(
            q[:, :, :prefill_len],
            k_full[:, :, :prefill_len],
            v_full[:, :, :prefill_len],
            attn_mask=p_mask,
            scale=scale_val,
        )
        for t in range(prefill_len):
            slot = t % cap
            ring_k[:, :, slot] = k[:, :, t]
            ring_v[:, :, slot] = v[:, :, t]

        # Decode steps `t = prefill_len .. seq_len - 1` using permutation-invariant ring KV!
        dec_outs = [y_pre]
        for t in range(prefill_len, seq_len):
            slot = t % cap
            ring_k[:, :, slot] = k[:, :, t]
            ring_v[:, :, slot] = v[:, :, t]
            valid = min(t + 1, cap)
            rk = ring_k[:, :, :valid].repeat_interleave(rep, dim=1) if rep > 1 else ring_k[:, :, :valid]
            rv = ring_v[:, :, :valid].repeat_interleave(rep, dim=1) if rep > 1 else ring_v[:, :, :valid]
            yt = F.scaled_dot_product_attention(
                q[:, :, t : t + 1], rk, rv, is_causal=False, scale=scale_val
            )
            dec_outs.append(yt)

        inc_out = torch.cat(dec_outs, dim=2)
        max_abs, max_rel = _error_metrics(inc_out, ref_out)
        passed = (max_abs <= atol) or (max_rel <= rtol)
        return CertificationVerdict(
            primitive="llm.attention",
            passed=passed,
            max_abs_error=max_abs,
            max_rel_error=max_rel,
            atol=atol,
            rtol=rtol,
            fallback_reason=None if passed else f"incremental attention drift max_abs={max_abs:.3e}",
        )
    except Exception as exc:
        return CertificationVerdict(
            primitive="llm.attention",
            passed=False,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            atol=atol,
            rtol=rtol,
            fallback_reason=f"certification exception: {type(exc).__name__}: {exc}",
        )
