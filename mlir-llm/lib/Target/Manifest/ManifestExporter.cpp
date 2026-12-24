//===- ManifestExporter.cpp - Export llm_manifest.json ----------*- C++ -*-===//
//
// Part of the MLIR-LLM Project.
// Licensed under the Apache License v2.0.
//
//===----------------------------------------------------------------------===//

#include "mlir-llm/Target/Manifest/ManifestExporter.h"
#include "mlir-llm/Dialect/LLM/IR/LLMAttrs.h"
#include "mlir-llm/Dialect/LLM/IR/LLMDialect.h"
#include "mlir-llm/Dialect/LLM/IR/LLMOps.h"
#include "mlir-llm/Dialect/LLM/IR/LLMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::llm;

static std::string typeToString(Type t) {
  std::string buf;
  llvm::raw_string_ostream os(buf);
  t.print(os);
  return buf;
}

static void writeStateSpecFields(llvm::json::OStream &j, int32_t layerIdx,
                                 Type t) {
  j.attribute("layer_index", layerIdx);
  if (auto kv = dyn_cast<KVCacheType>(t)) {
    j.attribute("kind", "kv_cache");
    j.attribute("mode", stringifyKVCacheMode(kv.getMode()));
    j.attribute("heads", kv.getHeads());
    j.attribute("head_dim", kv.getHeadDim());
    j.attribute("dtype", typeToString(kv.getDtype()));
    if (kv.getWindowSize())
      j.attribute("window_size", *kv.getWindowSize());
    if (kv.getKvLoraRank())
      j.attribute("kv_lora_rank", *kv.getKvLoraRank());
  } else if (auto rec = dyn_cast<RecurrentStateType>(t)) {
    j.attribute("kind", "recurrent_state");
    j.attribute("mode", stringifyRecurrentMode(rec.getMode()));
    j.attributeArray("shape", [&] {
      for (int64_t dim : rec.getShape())
        j.value(dim);
    });
    j.attribute("dtype", typeToString(rec.getDtype()));
  } else if (auto conv = dyn_cast<ConvStateType>(t)) {
    j.attribute("kind", "conv_state");
    j.attribute("kernel_size", conv.getKernelSize());
    j.attribute("channels", conv.getChannels());
    j.attribute("dtype", typeToString(conv.getDtype()));
  }
}

static void writeStateEntry(llvm::json::OStream &j, int32_t layerIdx, Type t) {
  j.object([&] { writeStateSpecFields(j, layerIdx, t); });
}

static bool isTruncatableState(Type t) {
  if (auto kv = dyn_cast<KVCacheType>(t))
    return !kv.getWindowSize().has_value() &&
           kv.getMode() != KVCacheMode::SlidingWindow;
  return false;
}

static void writeStateContractEntry(llvm::json::OStream &j, int32_t stateOrdinal,
                                    int32_t layerIdx, Type t) {
  j.object([&] {
    writeStateSpecFields(j, layerIdx, t);
    j.attribute("state_id", "state_" + std::to_string(stateOrdinal));
    if (auto kv = dyn_cast<KVCacheType>(t)) {
      bool windowed = kv.getWindowSize().has_value() ||
                      kv.getMode() == KVCacheMode::SlidingWindow;
      if (windowed) {
        j.attribute("representation", "kv_ring_window");
        j.attribute("retention", "window");
        if (kv.getWindowSize())
          j.attribute("retention_window", *kv.getWindowSize());
        else
          j.attribute("retention_window", "window");
        j.attribute("recoverability", "snapshot_only");
        j.attribute("infergen_recoverability", "length_bound");
        j.attribute("truncatable", false);
        j.attribute("truncate", "reject");
        j.attribute("eviction_policy", "sliding_window_ring");
        j.attribute("token_axis", 3);
      } else {
        j.attribute("representation", "kv_prefix");
        j.attribute("retention", "prefix");
        j.attribute("retention_window", "full_prefix");
        j.attribute("recoverability", "any_prefix");
        j.attribute("infergen_recoverability", "truncatable");
        j.attribute("truncatable", true);
        j.attribute("truncate", "slice_prefix");
        j.attribute("eviction_policy", "none");
        j.attribute("token_axis", 3);
      }
    } else if (auto conv = dyn_cast<ConvStateType>(t)) {
      j.attribute("representation", "conv_ring_window");
      j.attribute("retention", "window");
      j.attribute("retention_window", conv.getKernelSize());
      j.attribute("recoverability", "snapshot_only");
      j.attribute("infergen_recoverability", "length_bound");
      j.attribute("truncatable", false);
      j.attribute("truncate", "reject");
      j.attribute("eviction_policy", "conv_shift_ring");
      j.attribute("token_axis", nullptr);
    } else {
      j.attribute("representation", "recurrent");
      j.attribute("retention", "fixed");
      j.attribute("retention_window", 1);
      j.attribute("recoverability", "snapshot_only");
      j.attribute("infergen_recoverability", "length_bound");
      j.attribute("truncatable", false);
      j.attribute("truncate", "reject");
      j.attribute("eviction_policy", "in_place_overwrite");
      j.attribute("token_axis", nullptr);
    }
  });
}

LogicalResult mlir::llm::exportLLMManifestToJSON(Operation *op,
                                                 llvm::raw_ostream &os) {
  ModelOp modelOp = dyn_cast<ModelOp>(op);
  if (!modelOp) {
    op->walk([&](ModelOp m) {
      if (!modelOp)
        modelOp = m;
    });
  }
  if (!modelOp)
    return op->emitError("no llm.model operation found to export manifest");

  llvm::json::OStream j(os, /*IndentSize=*/2);
  j.object([&] {
    j.attribute("spec_version", "0.4");
    j.attribute("model_name", modelOp.getSymName());
    j.attribute("vocab_size", modelOp.getVocabSize());
    j.attribute("hidden_size", modelOp.getHiddenSize());
    if (auto weightsIdx = modelOp.getWeightsIndex())
      j.attribute("weights_index", *weightsIdx);

    if (auto profiles = modelOp.getProfiles()) {
      j.attributeArray("profiles", [&] {
        for (Attribute attr : *profiles) {
          if (auto prof = dyn_cast<ProfileAttr>(attr)) {
            j.object([&] {
              j.attribute("prefill_max_batch", prof.getPrefillMaxBatch());
              j.attribute("decode_max_batch", prof.getDecodeMaxBatch());
              j.attribute("max_context_len", prof.getMaxContextLen());
              j.attribute("speculative_tokens", prof.getSpeculativeTokens());
            });
          }
        }
      });
    }

    // Pipeline topology
    j.attributeObject("pipeline", [&] {
      for (Operation &child : modelOp.getBody().front()) {
        if (auto pipe = dyn_cast<PipelineOp>(&child)) {
          j.attributeArray("prefill_stages", [&] {
            for (Attribute a : pipe.getPrefillStages()) {
              if (auto sym = dyn_cast<FlatSymbolRefAttr>(a))
                j.value(sym.getValue());
            }
          });
          j.attributeArray("decode_stages", [&] {
            for (Attribute a : pipe.getDecodeStages()) {
              if (auto sym = dyn_cast<FlatSymbolRefAttr>(a))
                j.value(sym.getValue());
            }
          });
        }
      }
    });

    // Stages & IO contract
    StageOp prefillStage = nullptr;
    j.attributeArray("stages", [&] {
      for (Operation &child : modelOp.getBody().front()) {
        auto stage = dyn_cast<StageOp>(&child);
        if (!stage)
          continue;
        if (stage.getRole() == StageRole::Prefill)
          prefillStage = stage;

        j.object([&] {
          j.attribute("name", stage.getSymName());
          j.attribute("role", stringifyStageRole(stage.getRole()));
          if (auto modAttr = stage->getAttrOfType<StringAttr>("modality"))
            j.attribute("modality", modAttr.getValue());
          if (auto mergeAttr =
                  stage->getAttrOfType<IntegerAttr>("grid_merge_factor"))
            j.attribute("grid_merge_factor", mergeAttr.getInt());
          j.attributeArray("inputs", [&] {
            for (unsigned i = 0, e = stage.getNumArguments(); i < e; ++i) {
              j.object([&] {
                j.attribute("index", static_cast<int64_t>(i));
                j.attribute("type", typeToString(stage.getArgumentTypes()[i]));
                if (auto port = stage.getArgAttrOfType<PortAttr>(i, "llm.port")) {
                  j.attribute("port", stringifyPortKind(port.getKind()));
                  if (port.getDims())
                    j.attribute("dims", *port.getDims());
                }
              });
            }
          });
          j.attributeArray("outputs", [&] {
            for (unsigned i = 0, e = stage.getNumResults(); i < e; ++i) {
              j.object([&] {
                j.attribute("index", static_cast<int64_t>(i));
                j.attribute("type", typeToString(stage.getResultTypes()[i]));
                if (auto port =
                        stage.getResultAttrOfType<PortAttr>(i, "llm.port")) {
                  j.attribute("port", stringifyPortKind(port.getKind()));
                  if (port.getDims())
                    j.attribute("dims", *port.getDims());
                }
              });
            }
          });
        });
      }
    });

    // Collect unique state handles (deduplicating cross-layer shared KV handles)
    SmallVector<std::pair<int32_t, Type>> orderedStates;
    if (prefillStage && !prefillStage.getBody().empty()) {
      llvm::DenseMap<Value, int32_t> stateFirstLayer;
      for (Operation &child : prefillStage.getBody().front()) {
        auto layer = dyn_cast<LayerOp>(&child);
        if (!layer)
          continue;
        for (Value inp : layer.getInputs()) {
          if (isa<KVCacheType, RecurrentStateType, ConvStateType>(inp.getType()))
            stateFirstLayer.try_emplace(inp, layer.getIndex());
        }
      }
      bool addedFromArgs = false;
      for (BlockArgument arg : prefillStage.getBody().front().getArguments()) {
        if (isa<KVCacheType, RecurrentStateType, ConvStateType>(arg.getType())) {
          auto it = stateFirstLayer.find(arg);
          int32_t lidx = (it != stateFirstLayer.end()) ? it->second : 0;
          orderedStates.emplace_back(lidx, arg.getType());
          addedFromArgs = true;
        }
      }
      if (!addedFromArgs) {
        for (Operation &child : prefillStage.getBody().front()) {
          auto layer = dyn_cast<LayerOp>(&child);
          if (!layer)
            continue;
          for (Type inputType : layer.getInputs().getTypes()) {
            if (isa<KVCacheType, RecurrentStateType, ConvStateType>(inputType))
              orderedStates.emplace_back(layer.getIndex(), inputType);
          }
        }
      }
    }

    j.attributeArray("state_table", [&] {
      for (const auto &entry : orderedStates)
        writeStateEntry(j, entry.first, entry.second);
    });

    bool allTruncatable = true;
    for (const auto &entry : orderedStates) {
      if (!isTruncatableState(entry.second)) {
        allTruncatable = false;
        break;
      }
    }
    j.attributeObject("state_contracts", [&] {
      j.attribute("joint_recoverability",
                  allTruncatable ? "any_prefix" : "snapshot_only");
      j.attribute("infergen_recoverability",
                  allTruncatable ? "truncatable" : "length_bound");
      j.attribute("truncatable", allTruncatable);
      j.attributeArray("states", [&] {
        int32_t ord = 0;
        for (const auto &entry : orderedStates)
          writeStateContractEntry(j, ord++, entry.first, entry.second);
      });
    });
  });
  os << "\n";
  return success();
}

void mlir::llm::registerToLLMManifestTranslation() {
  TranslateFromMLIRRegistration registration(
      "llm-to-manifest",
      "Export an llm.model IR to standardized llm_manifest.json",
      [](Operation *op, llvm::raw_ostream &os) {
        return exportLLMManifestToJSON(op, os);
      },
      [](DialectRegistry &registry) { registry.insert<LLMDialect>(); });
}
