//===- LLMTypes.h - LLM Dialect types ---------------------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_H
#define MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_H

#include "mlir/IR/Types.h"
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h"

#define GET_TYPEDEF_CLASSES
#include "mlir-llm/Dialect/LLM/IR/LLMTypes.h.inc"

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMTYPES_H
