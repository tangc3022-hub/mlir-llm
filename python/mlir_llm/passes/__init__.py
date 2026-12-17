"""High-level boundary interception hooks for preserving `llm` semantics before Dynamo flattening."""

from .interception import InterceptionPlan, InterceptionRule, default_interception_plan

__all__ = [
    "InterceptionPlan",
    "InterceptionRule",
    "default_interception_plan",
]
