//===- LLMAttrs.cpp - LLM Dialect attributes implementation -----*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h"
#include "mlir-llm/Dialect/LLM/IR/LLMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::llm;

#include "mlir-llm/Dialect/LLM/IR/LLMEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.cpp.inc"

void LLMDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.cpp.inc"
      >();
}
