"""Generic model-agnostic LLM inference runtimes driven by `llm_manifest.json`."""

from .iree_runtime import IREELLMRuntime

__all__ = ["IREELLMRuntime"]
