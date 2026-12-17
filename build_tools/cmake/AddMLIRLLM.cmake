#-------------------------------------------------------------------------------------
# Reusable CMake helpers for MLIR-LLM (modeled after AddMLIRTensorRT.cmake)
#-------------------------------------------------------------------------------------

function(mlir_llm_add_tablegen_target target_name)
  add_public_tablegen_target(${target_name})
  if(TARGET mlir-llm-headers)
    add_dependencies(mlir-llm-headers ${target_name})
  endif()
endfunction()

function(add_mlir_llm_library name)
  cmake_parse_arguments(ARG
    "PARTIAL_SOURCES_INTENDED"
    ""
    "ADDITIONAL_HEADER_DIRS;DEPENDS;LINK_LIBS;LINK_COMPONENTS"
    ${ARGN}
  )

  set(_extra_args)
  if(ARG_PARTIAL_SOURCES_INTENDED)
    list(APPEND _extra_args PARTIAL_SOURCES_INTENDED)
  endif()

  add_mlir_library(${name}
    ${ARG_UNPARSED_ARGUMENTS}
    ${_extra_args}
    ADDITIONAL_HEADER_DIRS
      ${ARG_ADDITIONAL_HEADER_DIRS}
    DEPENDS
      ${ARG_DEPENDS}
    LINK_COMPONENTS
      ${ARG_LINK_COMPONENTS}
    LINK_LIBS PUBLIC
      ${ARG_LINK_LIBS}
  )

  target_include_directories(${name}
    PUBLIC
      $<BUILD_INTERFACE:${MLIR_LLM_SOURCE_DIR}/mlir-llm/include>
      $<BUILD_INTERFACE:${MLIR_LLM_BINARY_DIR}/mlir-llm/include>
  )
endfunction()

function(add_mlir_llm_capi_library name)
  cmake_parse_arguments(ARG
    ""
    ""
    "ADDITIONAL_HEADER_DIRS;DEPENDS;LINK_LIBS"
    ${ARGN}
  )

  add_mlir_public_c_api_library(${name}
    ${ARG_UNPARSED_ARGUMENTS}
    ADDITIONAL_HEADER_DIRS
      ${ARG_ADDITIONAL_HEADER_DIRS}
    DEPENDS
      ${ARG_DEPENDS}
    LINK_LIBS PUBLIC
      ${ARG_LINK_LIBS}
  )
endfunction()
