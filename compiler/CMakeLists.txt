# MLIR and LLVM are private to the offline tool. The runtime reads portable programs.
find_package(MLIR CONFIG REQUIRED)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddMLIR)
set(LLVM_TARGET_DEFINITIONS TFI.td)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
mlir_tablegen(TFIOps.h.inc -gen-op-decls)
mlir_tablegen(TFIOps.cpp.inc -gen-op-defs)
add_custom_target(tfi_ops DEPENDS ${TABLEGEN_OUTPUT})

# Tests generate their fixtures with the same MLIR lowering as the CLI.
# Neither the runtime library nor its consumers link this target.
add_library(tfi_compiler STATIC mdl.cpp compose.cpp emit.cpp recognition.cpp lowering.cpp)
add_dependencies(tfi_compiler tfi_ops)
target_include_directories(tfi_compiler PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../src)
target_include_directories(tfi_compiler SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(tfi_compiler PUBLIC tfi PRIVATE MLIRIR)
target_compile_options(tfi_compiler PRIVATE -Wall -Wextra)

# GNU ld 2.42 can relax a GOTPCRELX push in MLIRIR's type registration
# into a call to the type ID itself. Only the compiler and its tests link MLIRIR.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  execute_process(COMMAND "${CMAKE_LINKER}" --version OUTPUT_VARIABLE tfi_linker_version)
  if(tfi_linker_version MATCHES "^GNU ld [^\n]* 2\\.42([^0-9]|$)")
    target_link_options(tfi_compiler INTERFACE "LINKER:--no-relax")
  endif()
endif()

add_executable(tfi_compile compile.cpp)
target_include_directories(tfi_compile PRIVATE ../src)
target_link_libraries(tfi_compile PRIVATE tfi_compiler)
target_compile_options(tfi_compile PRIVATE -Wall -Wextra)
# Keep the SDK search path on installs that link the shared LLVM library.
set_target_properties(tfi_compile PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                                           INSTALL_RPATH "${LLVM_LIBRARY_DIRS}")
install(TARGETS tfi_compile RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
