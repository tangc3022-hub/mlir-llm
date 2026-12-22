"""High-level boundary interception hooks and graph-driven FX -> `llm` Dialect passes."""

from .fx_to_llm import FXToLLMDialectConverter, SynthesizedLLMProgram
from .interception import InterceptionPlan, InterceptionRule, default_interception_plan

__all__ = [
    "FXToLLMDialectConverter",
    "InterceptionPlan",
    "InterceptionRule",
    "SynthesizedLLMProgram",
    "default_interception_plan",
]
