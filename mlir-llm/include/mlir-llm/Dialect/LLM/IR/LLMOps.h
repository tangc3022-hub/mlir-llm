//===- LLMOps.h - LLM Dialect operations ------------------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_DIALECT_LLM_IR_LLMOPS_H
#define MLIR_LLM_DIALECT_LLM_IR_LLMOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h"
#include "mlir-llm/Dialect/LLM/IR/LLMDialect.h"
#include "mlir-llm/Dialect/LLM/IR/LLMTypes.h"

#define GET_OP_CLASSES
#include "mlir-llm/Dialect/LLM/IR/LLMOps.h.inc"

#endif // MLIR_LLM_DIALECT_LLM_IR_LLMOPS_H
