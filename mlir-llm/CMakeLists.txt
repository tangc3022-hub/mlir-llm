set(MLIR_LLM_DIALECT_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(MLIR_LLM_DIALECT_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")

include_directories("${MLIR_LLM_DIALECT_SOURCE_DIR}/include")
include_directories("${MLIR_LLM_DIALECT_BINARY_DIR}/include")

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)

if(MLIR_LLM_ENABLE_TESTING)
  add_subdirectory(test)
endif()
