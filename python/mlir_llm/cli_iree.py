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
        help="GPU architecture target (e.g. 'sm_80'/'sm_89'/'sm_120' for cuda, 'gfx942' for rocm, 'ampere'/'rdna3' for vulkan-spirv)",
    )
    parser.add_argument(
        "--max-cache-len",
        type=int,
        default=512,
        help="Pre-allocated KV cache sequence capacity",
    )
    parser.add_argument(
        "--opt-level",
        default="O3",
        choices=["", "O0", "O1", "O2", "O3"],
        help="Global IREE optimization level (default: O3)",
    )
    parser.add_argument(
        "--tuning-spec",
        default="",
        help="Optional path to an IREE transform-dialect tuning spec (.mlir / .mlirbc)",
    )
    parser.add_argument(
        "--enable-default-tuning-specs",
        action="store_true",
        help="Enable default GPU tuning specs shipped with IREE",
    )
    parser.add_argument(
        "--prefetch-num-stages",
        type=int,
        default=None,
        help="LLVMGPU shared-memory software prefetch pipeline stages (e.g. 2 or 3)",
    )
    parser.add_argument(
        "--enable-shared-memory-reuse",
        action="store_true",
        help="Enable LLVMGPU shared-memory reuse in vector distribution pipeline",
    )
    parser.add_argument(
        "--last-token-only",
        action="store_true",
        help="Slice only the final prompt token before prefill lm_head to accelerate TTFT",
    )
    parser.add_argument(
        "--no-decode-m1-specialization",
        action="store_true",
        help="Keep dynamic sequence length `?` in @decode instead of specializing seq_len=1",
    )
    parser.add_argument(
        "--no-inplace-tied-state",
        action="store_true",
        help="Disable in-place `iree.abi.tied` buffer tying on state outputs",
    )
    parser.add_argument(
        "--iree-arg",
        action="append",
        default=[],
        help="Additional raw flag forwarded to iree-compile (repeatable, e.g. --iree-arg=--iree-cuda-use-ptxas=true)",
    )
    parser.add_argument("--output-vmfb", default=None, help="Optional custom output .vmfb path")
    args = parser.parse_args(argv)

    opts = IREELoweringOptions(
        max_cache_len=args.max_cache_len,
        target_backend=args.backend,
        target_chip=args.target_chip,
        opt_level=args.opt_level,
        specialize_decode_seq_len_one=not args.no_decode_m1_specialization,
        tie_inplace_state_buffers=not args.no_inplace_tied_state,
        last_token_logits_only=args.last_token_only,
        tuning_spec_path=args.tuning_spec,
        enable_default_tuning_specs=args.enable_default_tuning_specs,
        prefetch_num_stages=args.prefetch_num_stages,
        enable_shared_memory_reuse=args.enable_shared_memory_reuse,
        extra_compile_args=tuple(args.iree_arg),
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
    parser.add_argument("--tokenizer", required=True, help="Path or HF ID for tokenizer / processor")
    parser.add_argument("--prompt", default="The capital of France is", help="Input prompt")
    parser.add_argument("--image", default=None, help="Optional input image path for multimodal VLM inference")
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Number of tokens to generate")
    parser.add_argument("--device", default="local-task", help="IREE runtime device (local-task, cuda, hip, vulkan)")
    parser.add_argument("--max-cache-len", type=int, default=512, help="KV cache capacity matching compiled VMFB")
    args = parser.parse_args(argv)

    rt = IREELLMRuntime(
        args.export_dir,
        args.vmfb,
        device=args.device,
        max_cache_len=args.max_cache_len,
    )

    if args.image is not None:
        from PIL import Image
        from transformers import AutoConfig, AutoProcessor

        processor = AutoProcessor.from_pretrained(args.tokenizer)
        hf_cfg = AutoConfig.from_pretrained(args.tokenizer)
        image = Image.open(args.image).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        proc_inputs = processor(text=[chat_text], images=[image], return_tensors="np")
        tokenizer = getattr(processor, "tokenizer", processor)
        gen_ids = rt.generate_greedy(
            proc_inputs["input_ids"],
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pixel_values=proc_inputs.get("pixel_values"),
            image_grid_thw=proc_inputs.get("image_grid_thw"),
            image_token_id=getattr(hf_cfg, "image_token_id", None),
        )
        print(tokenizer.decode(gen_ids, skip_special_tokens=True))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        prompt_ids = tokenizer(args.prompt, return_tensors="np")["input_ids"]
        gen_ids = rt.generate_greedy(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )
        print(args.prompt + tokenizer.decode(gen_ids, skip_special_tokens=True))
    return 0
