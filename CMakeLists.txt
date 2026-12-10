cmake_minimum_required(VERSION 3.12)
project(CASRPROJECT LANGUAGES CXX)

find_package(Eigen3 REQUIRED NO_MODULE)

# Header-only library: consumers inherit its headers and dependencies.
add_library(tiltedsbi INTERFACE)
add_library(tiltedsbi::tiltedsbi ALIAS tiltedsbi)
target_include_directories(tiltedsbi INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(tiltedsbi INTERFACE cxx_std_17)
target_link_libraries(tiltedsbi INTERFACE Eigen3::Eigen)


# C++17 by default (as used for the paper). PyTorch releases after 2.10 require
# C++20 in their headers: configure with -DCMAKE_CXX_STANDARD=20 for those.
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The learned-summary (neural network) pipelines need libtorch.
option(USE_TORCH "Link libtorch for TorchScript summary networks" OFF)
if(USE_TORCH)
  find_package(Torch REQUIRED)
endif()

# casr_executable(<name> <source> [TORCH])
function(casr_executable name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE tiltedsbi::tiltedsbi)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/experiments)
  if(USE_TORCH AND "TORCH" IN_LIST ARGN)
    target_compile_definitions(${name} PRIVATE USE_TORCH)
    target_link_libraries(${name} PRIVATE "${TORCH_LIBRARIES}")
  endif()
endfunction()

# Small executable examples use the same solvers and inference API as the drivers.
casr_executable(example_integrators examples/integrators.cpp)
casr_executable(example_hh_trajectory examples/hodgkin_huxley/trajectory.cpp)
casr_executable(example_hh_inference examples/hodgkin_huxley/inference.cpp)
foreach(model IN ITEMS lv rep nfkb)
  if(model STREQUAL "lv")
    set(example_folder lotka_volterra)
  elseif(model STREQUAL "rep")
    set(example_folder repressilator)
  else()
    set(example_folder nfkb)
  endif()
  foreach(task IN ITEMS trajectory inference)
    casr_executable(example_${model}_${task} examples/${example_folder}/${task}.cpp)
  endforeach()
endforeach()
target_compile_options(example_integrators PRIVATE -UNDEBUG)
if(USE_TORCH)
  casr_executable(example_abc_smc examples/abc_smc.cpp TORCH)
endif()

casr_executable(example_lv_oscillations examples/lotka_volterra/oscillations.cpp)

casr_executable(example_lv_prior_predictive examples/lotka_volterra/prior_predictive.cpp)
if(USE_TORCH)
  casr_executable(example_lv_learned_inference examples/lotka_volterra/learned_inference.cpp TORCH)
endif()

# Paper drivers are optional; examples build by default.
option(BUILD_EXPERIMENTS "Build the paper experiment drivers" OFF)
if(BUILD_EXPERIMENTS)
# Lotka--Volterra
casr_executable(lv_prepare_data          experiments/lotka_volterra/inference/lv_prepare_data.cpp)
casr_executable(lv_fit_whitening    experiments/lotka_volterra/inference/lv_fit_whitening.cpp TORCH)
casr_executable(lv_calibrate_tau  experiments/lotka_volterra/inference/lv_calibrate_tau.cpp TORCH)
casr_executable(lv_guided_abc_smc        experiments/lotka_volterra/inference/lv_guided_abc_smc.cpp TORCH)
casr_executable(abc_experiment           experiments/lotka_volterra/inference/abc_experiment.cpp TORCH)

# Repressilator
casr_executable(repressilator_prepare_data       experiments/repressilator/inference/repressilator_prepare_data.cpp)
casr_executable(rep_prepare_data_K20             experiments/repressilator/inference/rep_prepare_data_K20.cpp)
casr_executable(rep_fit_whitening           experiments/repressilator/inference/rep_fit_whitening.cpp TORCH)
casr_executable(rep_calibrate_tau                experiments/repressilator/inference/rep_calibrate_tau.cpp TORCH)
casr_executable(rep_guided_abc_smc               experiments/repressilator/inference/rep_guided_abc_smc.cpp TORCH)
casr_executable(repressilator_abc_experiment     experiments/repressilator/inference/repressilator_abc_experiment.cpp TORCH)
casr_executable(repressilator_summary_stability  experiments/repressilator/inference/repressilator_summary_stability.cpp TORCH)

# NF-kappa-B
casr_executable(nfkb_prepare_full11_data  experiments/nfkb/inference/nfkb_prepare_full11_data.cpp)
casr_executable(nfkb_fit_whitening   experiments/nfkb/inference/nfkb_fit_whitening.cpp TORCH)
casr_executable(nfkb_calibrate_tau        experiments/nfkb/inference/nfkb_calibrate_tau.cpp TORCH)
casr_executable(nfkb_guided_abc_smc       experiments/nfkb/inference/nfkb_guided_abc_smc.cpp TORCH)
casr_executable(nfkb_abc_experiment       experiments/nfkb/inference/nfkb_abc_experiment.cpp TORCH)
casr_executable(nfkb_summary_stability    experiments/nfkb/inference/nfkb_summary_stability.cpp TORCH)

# Stochastic Hodgkin--Huxley (hand-written summaries; no libtorch)
casr_executable(generate_hh_observed          experiments/hodgkin_huxley/generate_hh_observed.cpp)
casr_executable(hh_compare                    experiments/hodgkin_huxley/hh_compare.cpp)
casr_executable(hh_prepare_summary_data       experiments/hodgkin_huxley/hh_prepare_summary_data.cpp)
casr_executable(hh_fit_whitening experiments/hodgkin_huxley/hh_fit_whitening.cpp)
casr_executable(hh_guided_abc_smc             experiments/hodgkin_huxley/hh_guided_abc_smc.cpp)

endif()

# Optional build-time symbolic analysis; numerical targets never link SymbolicC++.
option(BUILD_SYMBOLIC_MODELS "Build SymbolicC++ CASR analysis and model generation" OFF)
if(BUILD_SYMBOLIC_MODELS)
  find_path(SYMBOLICCXX_INCLUDE_DIR NAMES symbolicc++.h)
  if(NOT SYMBOLICCXX_INCLUDE_DIR)
    message(FATAL_ERROR "Set SYMBOLICCXX_INCLUDE_DIR to the SymbolicC++ headers directory")
  endif()
  casr_executable(generate_symbolic_models examples/symbolic/generate_models.cpp)
  target_include_directories(generate_symbolic_models SYSTEM PRIVATE ${SYMBOLICCXX_INCLUDE_DIR})
  target_compile_options(generate_symbolic_models PRIVATE -UNDEBUG)
  set(symbolic_output ${CMAKE_CURRENT_BINARY_DIR}/generated_models)
  set(symbolic_headers)
  foreach(model LV Repressilator NFkB HH)
    list(APPEND symbolic_headers ${symbolic_output}/Generated${model}.hpp)
  endforeach()
  add_custom_command(OUTPUT ${symbolic_headers} ${symbolic_output}/casr_report.txt
    COMMAND $<TARGET_FILE:generate_symbolic_models> ${symbolic_output}
    DEPENDS generate_symbolic_models
    VERBATIM)
  add_custom_target(generate_casr_headers ALL DEPENDS ${symbolic_headers})

endif()
