set(INFINITRAIN_BACKEND "hygon" CACHE STRING "Hygon provider selector (hygon or legacy dcu)")
set_property(CACHE INFINITRAIN_BACKEND PROPERTY STRINGS hygon dcu)
string(TOLOWER "${INFINITRAIN_BACKEND}" INFINITRAIN_BACKEND)
if(NOT INFINITRAIN_BACKEND STREQUAL "hygon" AND NOT INFINITRAIN_BACKEND STREQUAL "dcu")
  message(FATAL_ERROR
    "This branch provides only the Hygon backend. "
    "Set INFINITRAIN_BACKEND=hygon (or the compatible dcu selector).")
endif()

set(INFINITRAIN_PROVIDER_ID "dcu")
get_filename_component(INFINITRAIN_BACKEND_DIR
  "${CMAKE_CURRENT_LIST_DIR}/../backends/dcu" ABSOLUTE)
set(INFINITRAIN_BACKEND_PRE_PROJECT
  "${INFINITRAIN_BACKEND_DIR}/cmake/pre_project.cmake")
