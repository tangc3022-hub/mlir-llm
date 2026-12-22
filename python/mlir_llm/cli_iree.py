"""CLI utilities for compiling exported `llm` Dialect IR to IREE `.vmfb` and running inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from .backends.iree import IREELoweringOptions, lower_and_compile_to_iree
from .runtime import IREELLMRuntime


def compile_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlir-llm-compile-iree",
        description="Lower an `mlir-llm` export directory to IREE MLIR and compile `.vmfb`.",
    )
    parser.add_argument(
        "--export-dir",
        required=True,
        help="Path to `mlir-llm-export` output directory containing MLIR + llm_manifest.json",
    )
    parser.add_argument(
        "--backend",
        default="llvm-cpu",
        choices=["llvm-cpu", "cuda", "rocm", "vulkan-spirv", "metal-spirv"],
        help="Target IREE HAL backend",
    )
    parser.add_argument(
        "--target-chip",
        default="",
        help="GPU architecture target (e.g. 'sm_80' for cuda, 'gfx942' for rocm, 'ampere'/'rdna3' for vulkan-spirv)",
    )
    parser.add_argument(
        "--max-cache-len",
        type=int,
        default=512,
        help="Pre-allocated KV cache sequence capacity",
    )
    parser.add_argument("--output-vmfb", default=None, help="Optional custom output .vmfb path")
    args = parser.parse_args(argv)

    opts = IREELoweringOptions(
        max_cache_len=args.max_cache_len,
        target_backend=args.backend,
        target_chip=args.target_chip,
    )
    vmfb_path, iree_mlir_path = lower_and_compile_to_iree(
        args.export_dir,
        output_vmfb=args.output_vmfb,
        options=opts,
    )
    print(f"Lowered IREE MLIR: {iree_mlir_path}")
    print(f"Compiled VMFB:     {vmfb_path} ({vmfb_path.stat().st_size / 1024:.1f} KB)")
    return 0


def run_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlir-llm-run-iree",
        description="Run autoregressive inference using generic `IREELLMRuntime` + external Safetensors.",
    )
    parser.add_argument("--export-dir", required=True, help="Path to `mlir-llm-export` directory")
    parser.add_argument("--vmfb", required=True, help="Path to compiled `.vmfb`")
    parser.add_argument("--tokenizer", required=True, help="Path or HF ID for tokenizer")
    parser.add_argument("--prompt", default="The capital of France is", help="Input prompt")
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Number of tokens to generate")
    parser.add_argument("--device", default="local-task", help="IREE runtime device (local-task, cuda, hip, vulkan)")
    parser.add_argument("--max-cache-len", type=int, default=512, help="KV cache capacity matching compiled VMFB")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    prompt_ids = tokenizer(args.prompt, return_tensors="np")["input_ids"]
    rt = IREELLMRuntime(
        args.export_dir,
        args.vmfb,
        device=args.device,
        max_cache_len=args.max_cache_len,
    )
    gen_ids = rt.generate_greedy(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
    )
    print(args.prompt + tokenizer.decode(gen_ids, skip_special_tokens=True))
    return 0
