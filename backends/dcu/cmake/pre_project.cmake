set(DCU_PATH "$ENV{DTK_PATH}" CACHE PATH "Hygon DTK SDK root")
if(NOT DCU_PATH)
  set(DCU_PATH "/opt/dtk" CACHE PATH "Hygon DTK SDK root" FORCE)
endif()
set(DCU_ARCH "" CACHE STRING "HIP offload architecture(s), e.g. gfx906 (semicolon separated)")

file(REAL_PATH "${DCU_PATH}" _DCU_PATH_REAL)
if(DEFINED DCU_CONFIGURED_SDK_ROOT AND NOT DCU_CONFIGURED_SDK_ROOT STREQUAL _DCU_PATH_REAL)
  message(FATAL_ERROR
    "This build directory was configured with DTK '${DCU_CONFIGURED_SDK_ROOT}', "
    "but DCU_PATH now selects '${_DCU_PATH_REAL}'. Use a fresh build directory.")
endif()

if(DEFINED DCU_CONFIGURED_ARCH AND NOT "${DCU_CONFIGURED_ARCH}" STREQUAL "${DCU_ARCH}")
  message(FATAL_ERROR
    "DCU_ARCH changed from '${DCU_CONFIGURED_ARCH}' to '${DCU_ARCH}'. "
    "Use a fresh build directory.")
endif()

function(_dcu_require_sdk_file name path)
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR
      "${name} was not found at '${path}'. Set DTK_PATH or -DDCU_PATH=<sdk-root>.")
  endif()
  file(REAL_PATH "${path}" _resolved)
  cmake_path(IS_PREFIX _DCU_PATH_REAL "${_resolved}" NORMALIZE _in_sdk)
  if(NOT _in_sdk)
    message(FATAL_ERROR
      "${name} resolves to '${_resolved}', outside selected DCU_PATH '${_DCU_PATH_REAL}'. "
      "Check the DTK installation and cached paths.")
  endif()
endfunction()

set(_DCU_COMPILER "${_DCU_PATH_REAL}/bin/hipcc")
_dcu_require_sdk_file(hipcc "${_DCU_COMPILER}")
if(CMAKE_CXX_COMPILER)
  file(REAL_PATH "${CMAKE_CXX_COMPILER}" _DCU_CXX_COMPILER_REAL)
  file(REAL_PATH "${_DCU_COMPILER}" _DCU_SELECTED_COMPILER_REAL)
  if(NOT _DCU_CXX_COMPILER_REAL STREQUAL _DCU_SELECTED_COMPILER_REAL)
    message(FATAL_ERROR
      "CMAKE_CXX_COMPILER resolves to '${_DCU_CXX_COMPILER_REAL}', but DCU_PATH selects '${_DCU_SELECTED_COMPILER_REAL}'. "
      "Use a fresh build directory for the selected DTK.")
  endif()
endif()
foreach(_dcu_env_var DTK_PATH ROCM_PATH HIP_PATH HIP_CLANG_PATH)
  if(NOT "$ENV{${_dcu_env_var}}" STREQUAL "")
    if(_dcu_env_var STREQUAL "HIP_PATH")
      set(_dcu_expected_env_path "${_DCU_PATH_REAL}/hip")
    elseif(_dcu_env_var STREQUAL "HIP_CLANG_PATH")
      set(_dcu_expected_env_path "${_DCU_PATH_REAL}/llvm/bin")
    else()
      set(_dcu_expected_env_path "${_DCU_PATH_REAL}")
    endif()
    file(REAL_PATH "$ENV{${_dcu_env_var}}" _dcu_actual_env_path)
    file(REAL_PATH "${_dcu_expected_env_path}" _dcu_expected_env_path_real)
    if(NOT _dcu_actual_env_path STREQUAL _dcu_expected_env_path_real)
      message(FATAL_ERROR
        "${_dcu_env_var} points to '${_dcu_actual_env_path}', but DCU_PATH selects '${_DCU_PATH_REAL}'. "
        "Initialize the matching DTK environment before configuring.")
    endif()
  endif()
endforeach()

foreach(_dcu_env_var CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH)
  if(NOT "$ENV{${_dcu_env_var}}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{${_dcu_env_var}}" _dcu_env_entries)
    foreach(_dcu_entry IN LISTS _dcu_env_entries)
      if(_dcu_entry STREQUAL "")
        continue()
      endif()
      file(REAL_PATH "${_dcu_entry}" _dcu_entry_real)
      cmake_path(IS_PREFIX _DCU_PATH_REAL "${_dcu_entry_real}" NORMALIZE _dcu_in_sdk)
      if(NOT _dcu_in_sdk AND
         (_dcu_entry MATCHES "/dtk(-[^/]+)?(/|$)" OR _dcu_entry_real MATCHES "/dtk(-[^/]+)?(/|$)"))
        message(FATAL_ERROR
          "${_dcu_env_var} contains '${_dcu_entry_real}', outside selected DCU_PATH '${_DCU_PATH_REAL}'. "
          "Clear stale DTK paths or initialize the selected SDK environment before configuring.")
      endif()
    endforeach()
  endif()
endforeach()

if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${_DCU_COMPILER}" CACHE FILEPATH "DCU C++ compiler")
endif()
set(DCU_CONFIGURED_SDK_ROOT "${_DCU_PATH_REAL}" CACHE INTERNAL "Resolved DTK root used for compiler probes")
set(DCU_CONFIGURED_ARCH "${DCU_ARCH}" CACHE INTERNAL "DTK targets used for compiler probes")
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

foreach(_arch IN LISTS DCU_ARCH)
  string(APPEND CMAKE_CXX_FLAGS_INIT " --offload-arch=${_arch}")
endforeach()
unset(_arch)

list(PREPEND CMAKE_PREFIX_PATH "${_DCU_PATH_REAL}" "${_DCU_PATH_REAL}/llvm")
set(USE_CUDA OFF)
set(USE_NCCL OFF)
set(USE_OMP ON)
set(BUILD_SHARED_LIBS OFF)
unset(_DCU_COMPILER)
