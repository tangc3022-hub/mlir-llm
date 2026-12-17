//===- mlir-llm-translate.cpp - MLIR-LLM translation driver -----*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Target/Manifest/ManifestExporter.h"
#include "mlir/InitAllTranslations.h"
#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

int main(int argc, char **argv) {
  mlir::llm::registerToLLMManifestTranslation();
  return failed(
      mlir::mlirTranslateMain(argc, argv, "MLIR-LLM translation driver\n"));
}
