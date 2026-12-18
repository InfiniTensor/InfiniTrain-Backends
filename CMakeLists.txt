cmake_minimum_required(VERSION 3.28)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/select_hygon_backend.cmake")
if(NOT EXISTS "${INFINITRAIN_BACKEND_PRE_PROJECT}")
  message(FATAL_ERROR
    "Unknown or incomplete InfiniTrain backend '${INFINITRAIN_BACKEND}': "
    "${INFINITRAIN_BACKEND_PRE_PROJECT} was not found.")
endif()

if(USE_CUDA)
  message(FATAL_ERROR
    "USE_CUDA=ON is incompatible with the '${INFINITRAIN_BACKEND}' "
    "PrivateUse1 provider. Configure with -DUSE_CUDA=OFF or use a separate "
    "build directory.")
endif()

include("${INFINITRAIN_BACKEND_PRE_PROJECT}")

project(InfiniTrainBackends VERSION 0.1.0 LANGUAGES CXX)

option(INFINITRAIN_BACKENDS_BUILD_EXAMPLES
  "Build backend-enabled InfiniTrain examples" ${PROJECT_IS_TOP_LEVEL})

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(INFINITRAIN_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/InfiniTrain"
    CACHE PATH "InfiniTrain source tree (normally the pinned submodule)")
if(NOT EXISTS "${INFINITRAIN_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "InfiniTrain was not found at ${INFINITRAIN_SOURCE_DIR}. "
    "Run git submodule update --init --recursive or set INFINITRAIN_SOURCE_DIR.")
endif()

if(NOT EXISTS "${INFINITRAIN_SOURCE_DIR}/infini_train/include/core/privateuse1_backend.h")
  message(FATAL_ERROR
    "The selected InfiniTrain source lacks the PrivateUse1 extension API. "
    "Use the pinned framework via scripts/bootstrap_infinitrain.sh.")
endif()

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_pinned_infinitrain.py"
    "${INFINITRAIN_SOURCE_DIR}"
  RESULT_VARIABLE _infinitrain_pin_result
  OUTPUT_VARIABLE _infinitrain_pin_output
  ERROR_VARIABLE _infinitrain_pin_error)
if(NOT _infinitrain_pin_result EQUAL 0)
  message(FATAL_ERROR "The selected InfiniTrain does not match the fixed framework pin.\n${_infinitrain_pin_output}${_infinitrain_pin_error}")
endif()
string(STRIP "${_infinitrain_pin_output}" _infinitrain_pin_output)
message(STATUS "${_infinitrain_pin_output}")

set(_framework_dependencies eigen gflags glog)
if(BUILD_TEST)
  list(APPEND _framework_dependencies googletest)
endif()
foreach(_dep IN LISTS _framework_dependencies)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_bundled_dependency.py"
      "${INFINITRAIN_SOURCE_DIR}" "${_dep}"
    RESULT_VARIABLE _dep_result
    OUTPUT_VARIABLE _dep_output
    ERROR_VARIABLE _dep_error)
  if(NOT _dep_result EQUAL 0)
    message(FATAL_ERROR "Could not verify ${_dep}.\n${_dep_output}${_dep_error}")
  endif()
  string(STRIP "${_dep_output}" _dep_output)
  message(STATUS "${_dep_output}")
endforeach()

add_subdirectory("${INFINITRAIN_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/InfiniTrain")
if(INFINITRAIN_BACKENDS_BUILD_EXAMPLES AND NOT TARGET infini_run)
  add_subdirectory(
    "${INFINITRAIN_SOURCE_DIR}/tools/infini_run"
    "${CMAKE_CURRENT_BINARY_DIR}/InfiniTrain/tools/infini_run")
  set_target_properties(infini_run PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
if(BUILD_TEST)
  enable_testing()
endif()
add_subdirectory("${INFINITRAIN_BACKEND_DIR}" "backends/${INFINITRAIN_PROVIDER_ID}")
