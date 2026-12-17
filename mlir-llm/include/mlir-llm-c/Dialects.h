//===- Dialects.h - C API for LLM Dialect -----------------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_C_DIALECTS_H
#define MLIR_LLM_C_DIALECTS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(LLM, llm);

#ifdef __cplusplus
}
#endif

#endif // MLIR_LLM_C_DIALECTS_H
