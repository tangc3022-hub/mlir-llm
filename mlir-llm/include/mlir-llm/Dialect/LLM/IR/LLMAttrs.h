//===- LLMAttrs.h - LLM Dialect attributes & enums --------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_H
#define MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"

#include "mlir-llm/Dialect/LLM/IR/LLMEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h.inc"

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMATTRS_H
