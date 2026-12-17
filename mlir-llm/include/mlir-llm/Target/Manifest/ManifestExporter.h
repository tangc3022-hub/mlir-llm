//===- ManifestExporter.h - Export llm_manifest.json ------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LLM_TARGET_MANIFEST_MANIFESTEXPORTER_H
#define MLIR_LLM_TARGET_MANIFEST_MANIFESTEXPORTER_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
class Operation;
} // namespace mlir

namespace mlir::llm {

/// Exports an `llm.model` (or top-level `builtin.module` containing one) into
/// the standardized `llm_manifest.json` compiler-runtime contract.
LogicalResult exportLLMManifestToJSON(Operation *op, llvm::raw_ostream &os);

/// Registers the `--llm-to-manifest` translation for `mlir-llm-translate`.
void registerToLLMManifestTranslation();

} // namespace mlir::llm

#endif // MLIR_LLM_TARGET_MANIFEST_MANIFESTEXPORTER_H
