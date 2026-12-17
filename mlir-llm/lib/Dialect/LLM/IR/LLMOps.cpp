//===- LLMOps.cpp - LLM Dialect operations & verifiers ----------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Dialect/LLM/IR/LLMOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::llm;

#define GET_OP_CLASSES
#include "mlir-llm/Dialect/LLM/IR/LLMOps.cpp.inc"

static bool isLLMStateType(Type type) {
  return isa<KVCacheType, RecurrentStateType, ConvStateType>(type);
}

static SmallVector<Type> collectStateTypes(TypeRange types) {
  SmallVector<Type> states;
  for (Type t : types) {
    if (isLLMStateType(t))
      states.push_back(t);
  }
  return states;
}

//===----------------------------------------------------------------------===//
// ModelOp
//===----------------------------------------------------------------------===//

LogicalResult ModelOp::verify() {
  StageOp prefillStage = nullptr;
  StageOp decodeStage = nullptr;

  for (Operation &op : getBody().front()) {
    auto stage = dyn_cast<StageOp>(&op);
    if (!stage)
      continue;
    if (stage.getRole() == StageRole::Prefill)
      prefillStage = stage;
    else if (stage.getRole() == StageRole::Decode)
      decodeStage = stage;
  }

  if (!prefillStage)
    return emitOpError("must contain at least one stage with role 'prefill'");
  if (!decodeStage)
    return emitOpError("must contain at least one stage with role 'decode'");

  SmallVector<Type> prefillStates =
      collectStateTypes(prefillStage.getArgumentTypes());
  SmallVector<Type> decodeStates =
      collectStateTypes(decodeStage.getArgumentTypes());

  if (prefillStates != decodeStates) {
    return emitOpError(
        "state table mismatch: 'prefill' and 'decode' stages must declare "
        "identical per-layer state types");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// StageOp
//===----------------------------------------------------------------------===//

ParseResult StageOp::parse(OpAsmParser &parser, OperationState &result) {
  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  StageRoleAttr roleAttr;
  if (parser.parseKeyword("role") || parser.parseEqual() ||
      parser.parseAttribute(roleAttr, "role", result.attributes))
    return failure();

  SmallVector<OpAsmParser::Argument> arguments;
  SmallVector<Type> resultTypes;
  SmallVector<DictionaryAttr> resultAttrs;
  bool isVariadic = false;

  if (function_interface_impl::parseFunctionSignatureWithArguments(
          parser, /*allowVariadic=*/false, arguments, isVariadic, resultTypes,
          resultAttrs))
    return failure();

  SmallVector<Type> argTypes;
  argTypes.reserve(arguments.size());
  for (const auto &arg : arguments)
    argTypes.push_back(arg.type);

  auto fnType = parser.getBuilder().getFunctionType(argTypes, resultTypes);
  result.addAttribute(getFunctionTypeAttrName(result.name),
                      TypeAttr::get(fnType));

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  call_interface_impl::addArgAndResultAttrs(
      parser.getBuilder(), result, arguments, resultAttrs,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));

  Region *body = result.addRegion();
  SMLoc loc = parser.getCurrentLocation();
  OptionalParseResult parseResult =
      parser.parseOptionalRegion(*body, arguments, /*enableNameShadowing=*/false);
  if (parseResult.has_value()) {
    if (failed(*parseResult))
      return failure();
    if (body->empty())
      return parser.emitError(loc, "expected non-empty stage body");
  }
  return success();
}

void StageOp::print(OpAsmPrinter &p) {
  p << ' ';
  p.printSymbolName(getSymName());
  p << " role = " << getRoleAttr();
  function_interface_impl::printFunctionSignature(
      p, *this, getArgumentTypes(), /*isVariadic=*/false, getResultTypes());
  function_interface_impl::printFunctionAttributes(
      p, *this,
      {getFunctionTypeAttrName(), getArgAttrsAttrName(), getResAttrsAttrName(),
       getRoleAttrName()});
  if (!getBody().empty()) {
    p << ' ';
    p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/true);
  }
}

LogicalResult StageOp::verify() {
  if (getBody().empty())
    return success();

  // Verify contiguous, unique layer indices starting from 0.
  llvm::DenseMap<int32_t, LayerOp> seenIndices;
  int32_t maxIndex = -1;
  for (Operation &op : getBody().front()) {
    auto layer = dyn_cast<LayerOp>(&op);
    if (!layer)
      continue;
    int32_t idx = layer.getIndex();
    if (idx < 0)
      return layer.emitOpError("layer index must be non-negative");
    if (!seenIndices.try_emplace(idx, layer).second)
      return layer.emitOpError("duplicate layer index ") << idx;
    if (idx > maxIndex)
      maxIndex = idx;
  }

  if (!seenIndices.empty() &&
      static_cast<int32_t>(seenIndices.size()) != maxIndex + 1) {
    return emitOpError("layer indices inside a stage must be contiguous "
                       "starting from 0");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// LayerOp
//===----------------------------------------------------------------------===//

LogicalResult LayerOp::verify() {
  SmallVector<Type> inStates = collectStateTypes(getInputs().getTypes());
  SmallVector<Type> outStates = collectStateTypes(getResults().getTypes());
  if (inStates != outStates) {
    return emitOpError(
        "layer input and output state handle types must match strictly");
  }

  auto yieldOp = dyn_cast<YieldOp>(getBody().front().getTerminator());
  if (!yieldOp)
    return emitOpError("expected llm.yield terminator");
  if (yieldOp.getOperands().getTypes() != getResults().getTypes()) {
    return emitOpError("llm.yield operand types must match llm.layer result "
                       "types");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// MoEOp
//===----------------------------------------------------------------------===//

LogicalResult MoEOp::verify() {
  if (getNumExperts() <= 0)
    return emitOpError("num_experts must be positive");
  if (getTopK() <= 0 || getTopK() > getNumExperts())
    return emitOpError("top_k must be in [1, num_experts]");

  if (!getBody().empty()) {
    auto yieldOp = dyn_cast<YieldOp>(getBody().front().getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1 ||
        yieldOp.getOperand(0).getType() != getOutput().getType()) {
      return emitOpError(
          "optional reference region must yield a single value matching the "
          "llm.moe result type");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// StateUpdateOp
//===----------------------------------------------------------------------===//

LogicalResult StateUpdateOp::verify() {
  if (getState().getType() != getNewState().getType()) {
    return emitOpError("updated state type must match input state type");
  }
  return success();
}
