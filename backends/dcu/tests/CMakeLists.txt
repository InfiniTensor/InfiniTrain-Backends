if(TARGET test_checkpoint_dcu)
  set(_trainer_source "${INFINITRAIN_SOURCE_DIR}/tests/checkpoint/test_trainer_state.cc")
  get_target_property(_checkpoint_sources test_checkpoint_dcu SOURCES)
  if(_trainer_source IN_LIST _checkpoint_sources)
    file(READ "${_trainer_source}" _trainer_test)
    set(_end_read "std::string content((std::istreambuf_iterator<char>(ifs)),\n                      std::istreambuf_iterator<char>());")
    string(REPLACE "${_end_read}" "${_end_read}\n  ifs.close();" _trainer_fixed "${_trainer_test}")
    if(NOT _trainer_fixed STREQUAL _trainer_test)
      set(_trainer_copy "${CMAKE_CURRENT_BINARY_DIR}/test_trainer_state.cc")
      file(CONFIGURE OUTPUT "${_trainer_copy}" CONTENT "@_trainer_fixed@" @ONLY)
      list(REMOVE_ITEM _checkpoint_sources "${_trainer_source}")
      list(APPEND _checkpoint_sources "${_trainer_copy}")
      set_property(TARGET test_checkpoint_dcu PROPERTY SOURCES "${_checkpoint_sources}")
    endif()
  endif()
endif()

infini_train_add_test(
  TEST_NAME test_cast_alignment_dcu
  SOURCES test_cast_alignment.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_cast_alignment_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

infini_train_add_test(
  TEST_NAME test_exact_gelu_dcu
  SOURCES test_exact_gelu.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)

target_include_directories(test_exact_gelu_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

infini_train_add_test(
  TEST_NAME test_comm_dcu
  SOURCES test_comm.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  TEST_FILTER "-DcuCommMultiDevice.*"
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_comm_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

set(FM9GV_TEST_SOURCES
  ../examples/fm9gv/checkpoint_loader.cc
  ../examples/fm9gv/model.cc
  ../examples/fm9gv/multimodal_model.cc
  ../examples/fm9gv/ops.cc
  ../examples/fm9gv/vision_encoder.cc
  ../examples/fm9gv/resampler.cc
  ../examples/fm9gv/resampler_ops.cc
  ../examples/fm9gv/nncompat/causal_self_attention.cc
  ../examples/fm9gv/nncompat/mlp.cc
  ../examples/fm9gv/nncompat/transformer.cc
  ../examples/fm9gv/nncompat/utils.cc
  "${INFINITRAIN_SOURCE_DIR}/example/common/utils.cc")
infini_train_add_test(
  TEST_NAME test_fm9gv_freeze_dcu
  SOURCES test_fm9gv_freeze.cc ${FM9GV_TEST_SOURCES}
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_fm9gv_freeze_dcu PRIVATE
  "${INFINITRAIN_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../examples"
  "${CMAKE_CURRENT_SOURCE_DIR}/../examples/fm9gv")

add_executable(test_sha256_dcu test_sha256.cc)
target_include_directories(test_sha256_dcu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../examples")
add_test(NAME test_sha256_dcu COMMAND test_sha256_dcu)
set_tests_properties(test_sha256_dcu PROPERTIES LABELS "dcu;cpu" TIMEOUT 30)

if(INFINITRAIN_DCU_WITH_RCCL)
  add_test(NAME test_comm_multigpu_dcu
    COMMAND $<TARGET_FILE:test_comm_dcu> --gtest_filter=DcuCommMultiDevice.*)
  set_tests_properties(test_comm_multigpu_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu" TIMEOUT 120 RUN_SERIAL TRUE)
  find_package(Threads REQUIRED)
  add_executable(test_rccl_dcu test_rccl.cc)
  target_include_directories(test_rccl_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")
  target_link_libraries(test_rccl_dcu PRIVATE
    InfiniTrain::Backend::DCUExecutable Threads::Threads)
  add_test(NAME test_rccl_dcu COMMAND test_rccl_dcu)
  set_tests_properties(test_rccl_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu;rccl"
    TIMEOUT 300 RUN_SERIAL TRUE)
  find_program(DCU_TEST_BASH_EXECUTABLE NAMES bash REQUIRED)
  add_test(NAME test_rccl_multiprocess_dcu
    COMMAND "${DCU_TEST_BASH_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/run_rccl_multiprocess.sh" "$<TARGET_FILE:test_rccl_dcu>")
  set_tests_properties(test_rccl_multiprocess_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware;multigpu;rccl;multiprocess"
    TIMEOUT 300 RUN_SERIAL TRUE)
  option(INFINITRAIN_DCU_TEST_EIGHT_RANKS "Register tests requiring eight visible DCUs" OFF)
  if(INFINITRAIN_DCU_TEST_EIGHT_RANKS)
    add_test(NAME test_rccl_eight_rank_dcu COMMAND $<TARGET_FILE:test_rccl_dcu>)
    set_tests_properties(test_rccl_eight_rank_dcu PROPERTIES
      LABELS "dcu;accelerator;hardware;multigpu;rccl;eight_rank"
      ENVIRONMENT "DCU_TEST_RANKS=8" TIMEOUT 360 RUN_SERIAL TRUE)
    add_test(NAME test_rccl_eight_rank_multiprocess_dcu
      COMMAND "${DCU_TEST_BASH_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/run_rccl_multiprocess.sh" "$<TARGET_FILE:test_rccl_dcu>" 8)
    set_tests_properties(test_rccl_eight_rank_multiprocess_dcu PROPERTIES
      LABELS "dcu;accelerator;hardware;multigpu;rccl;eight_rank;multiprocess"
      TIMEOUT 300 RUN_SERIAL TRUE)
  endif()
endif()

infini_train_add_test(
  TEST_NAME test_topk_nonfinite_dcu
  SOURCES tinymixtral_topk_regression.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_topk_nonfinite_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

infini_train_add_test(
  TEST_NAME test_pageable_d2h_dcu
  SOURCES test_pageable_d2h.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_pageable_d2h_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

infini_train_add_test(
  TEST_NAME test_layernorm_mixed_dcu
  SOURCES test_layernorm_mixed.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_layernorm_mixed_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

infini_train_add_test(
  TEST_NAME test_indexing_dcu
  SOURCES test_indexing.cc
  TEST_MAIN_TARGET infini_train_test_main_dcu
  LINK_LIBRARIES InfiniTrain::Backend::DCUExecutable
  LABELS dcu accelerator hardware
  TEST_TIMEOUT 120
  BINARY_REGISTRATION RUN_SERIAL SKIP_DEFAULT_FRAMEWORK_LINK)
target_include_directories(test_indexing_dcu PRIVATE "${INFINITRAIN_SOURCE_DIR}")

if(INFINITRAIN_BACKENDS_BUILD_EXAMPLES)
  add_test(NAME test_fm9gv_sample_dcu
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_fm9gv_sample.py"
            $<TARGET_FILE:dcu_fm9gv_multimodal_alignment>)
  set_tests_properties(test_fm9gv_sample_dcu PROPERTIES
    LABELS "dcu;accelerator;hardware" TIMEOUT 180 RUN_SERIAL TRUE)
endif()
