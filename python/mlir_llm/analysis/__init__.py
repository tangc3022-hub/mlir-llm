"""InferGen-inspired FX graph analysis for model-agnostic `llm` Dialect synthesis.

Implements:
  - Logical time-axis coordinate propagation & prefix stability analysis (`time_coord.py`)
  - Cross-token region extraction, producer-keyed state retention/sharing, and
    joint prefix recoverability synthesis (`region_extractor.py`)
"""

from .region_extractor import (
    CrossTokenRegion,
    GraphAnalysisResult,
    StateContract,
    analyze_exported_program,
)
from .time_coord import NodeTimeInfo, analyze_time_and_stability, extract_layer_index

__all__ = [
    "CrossTokenRegion",
    "GraphAnalysisResult",
    "NodeTimeInfo",
    "StateContract",
    "analyze_exported_program",
    "analyze_time_and_stability",
    "extract_layer_index",
]
