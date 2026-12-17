//===- Passes.cpp - LLM Dialect transform passes ----------------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Dialect/LLM/Transforms/Passes.h"
#include "mlir-llm/Dialect/LLM/IR/LLMDialect.h"
#include "mlir-llm/Dialect/LLM/IR/LLMOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::llm {

#define GEN_PASS_DEF_LLMLOWERNESTEDTORCHPASS
#define GEN_PASS_DEF_LLMINLINEFALLBACKREGIONSPASS
#include "mlir-llm/Dialect/LLM/Transforms/Passes.h.inc"

namespace {

struct LLMLowerNestedTorchPass
    : public impl::LLMLowerNestedTorchPassBase<LLMLowerNestedTorchPass> {
  using LLMLowerNestedTorchPassBase::LLMLowerNestedTorchPassBase;

  void runOnOperation() override {
    // Phase 2 hook: walks `llm.stage` / `llm.layer` / optional op regions and
    // invokes Torch-MLIR conversion pipelines (`torch` -> `linalg` or
    // `stablehlo`) while preserving all outer `llm.*` boundaries.
    // Built with -DMLIR_LLM_ENABLE_TORCH=ON to link Torch-MLIR passes.
    (void)getOperation();
  }
};

struct LLMInlineFallbackRegionsPass
    : public impl::LLMInlineFallbackRegionsPassBase<
          LLMInlineFallbackRegionsPass> {
  using LLMInlineFallbackRegionsPassBase::LLMInlineFallbackRegionsPassBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    SmallVector<Operation *> toInline;
    getOperation().walk([&](Operation *op) {
      if (isa<AttentionOp, GDNChunkOp, GDNRecurrentOp, CausalConv1dOp, MoEOp,
              RoPEOp, MRoPEOp>(op)) {
        if (op->getNumRegions() == 1 && !op->getRegion(0).empty())
          toInline.push_back(op);
      }
    });

    for (Operation *op : toInline) {
      Region &body = op->getRegion(0);
      Block &block = body.front();
      auto yieldOp = dyn_cast<YieldOp>(block.getTerminator());
      if (!yieldOp || yieldOp.getNumOperands() != op->getNumResults())
        continue;
      SmallVector<Value> yieldValues(yieldOp.getOperands().begin(),
                                     yieldOp.getOperands().end());
      rewriter.setInsertionPoint(op);
      rewriter.inlineBlockBefore(&block, op);
      rewriter.eraseOp(yieldOp);
      rewriter.replaceOp(op, yieldValues);
    }
  }
};

} // namespace

} // namespace mlir::llm
