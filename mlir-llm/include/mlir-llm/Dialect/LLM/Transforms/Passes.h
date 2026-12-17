//===- Passes.h - LLM Dialect transform passes ------------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_H
#define MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::llm {

#define GEN_PASS_DECL
#include "mlir-llm/Dialect/LLM/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "mlir-llm/Dialect/LLM/Transforms/Passes.h.inc"

} // namespace mlir::llm

#endif // MLIR_LLM_DIALECT_LLM_TRANSFORMS_PASSES_H
