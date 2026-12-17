import os
import lit.formats
from lit.llvm import llvm_config

config.name = "MLIR-LLM"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.mlir_llm_obj_root, "test")

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])
llvm_config.use_default_substitutions()

tool_dirs = [config.mlir_llm_tools_dir, config.llvm_tools_dir]
tools = ["mlir-llm-opt", "mlir-llm-translate", "FileCheck", "not"]
llvm_config.add_tool_substitutions(tools, tool_dirs)
