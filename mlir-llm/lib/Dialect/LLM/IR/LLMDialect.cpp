//===- LLMDialect.cpp - LLM Dialect implementation --------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Dialect/LLM/IR/LLMDialect.h"
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h"
#include "mlir-llm/Dialect/LLM/IR/LLMOps.h"
#include "mlir-llm/Dialect/LLM/IR/LLMTypes.h"

#include "mlir-llm/Dialect/LLM/IR/LLMDialect.cpp.inc"

using namespace mlir;
using namespace mlir::llm;

void LLMDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "mlir-llm/Dialect/LLM/IR/LLMOps.cpp.inc"
      >();
  registerTypes();
  registerAttributes();
}
