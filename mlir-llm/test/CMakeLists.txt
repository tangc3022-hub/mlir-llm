configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(MLIR_LLM_TEST_DEPENDS
  mlir-llm-opt
  mlir-llm-translate
)

if(TARGET FileCheck)
  list(APPEND MLIR_LLM_TEST_DEPENDS FileCheck count not)
endif()

add_lit_testsuite(check-mlir-llm "Running the mlir-llm regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MLIR_LLM_TEST_DEPENDS}
)

if(TARGET check-all-mlir-llm)
  add_dependencies(check-all-mlir-llm check-mlir-llm)
endif()
