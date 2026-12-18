function(add_mlu_example target_name output_name)
  add_executable(${target_name} ${ARGN})
  # Reuse the upstream example sources while injecting this provider's
  # declaration and registration callback.
  target_compile_definitions(${target_name} PRIVATE
    INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER=\"infini_train_mlu/backend.h\"
    INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR=infini_train::backends::mlu::RegisterBackend
  )
  target_link_libraries(${target_name} PRIVATE
    InfiniTrain::Backend::MLUExecutable)
  set_target_properties(${target_name} PROPERTIES
    OUTPUT_NAME ${output_name}
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endfunction()

function(add_mlu_model_example model_name)
  set(model_dir "${INFINITRAIN_SOURCE_DIR}/example/${model_name}")
  set(model_sources
    "${INFINITRAIN_SOURCE_DIR}/example/common/tiny_shakespeare_dataset.cc"
    "${INFINITRAIN_SOURCE_DIR}/example/common/utils.cc"
    "${model_dir}/checkpoint_loader.cc"
  )
  if(NOT "${model_name}" STREQUAL "mixtral")
    list(APPEND model_sources
      "${INFINITRAIN_SOURCE_DIR}/example/common/tokenizer.cc")
  endif()

  list(APPEND model_sources "${model_dir}/main.cc")

  add_mlu_example("mlu_${model_name}" "${model_name}" ${model_sources})
endfunction()

add_mlu_model_example(gpt2)
add_mlu_model_example(llama3)
add_mlu_model_example(mixtral)
add_mlu_model_example(qwen3)
