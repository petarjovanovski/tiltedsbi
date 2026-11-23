cmake_minimum_required(VERSION 3.12)
project(CASRPROJECT LANGUAGES CXX)

include(CTest)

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
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(USE_TORCH AND "TORCH" IN_LIST ARGN)
    target_compile_definitions(${name} PRIVATE USE_TORCH)
    target_link_libraries(${name} PRIVATE "${TORCH_LIBRARIES}")
  endif()
endfunction()

if(BUILD_TESTING)
  foreach(test_name rejection_bank tilting_mechanism nfkb_paired_pipeline inference_smoke)
    casr_executable(test_${test_name} tests/test_${test_name}.cpp)
    target_compile_options(test_${test_name} PRIVATE -UNDEBUG)
    add_test(NAME ${test_name} COMMAND test_${test_name})
  endforeach()
endif()

# Small executable examples use the same solvers and inference API as the drivers.
casr_executable(example_integrators examples/integrators.cpp)
target_include_directories(example_integrators PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(example_integrators PRIVATE -UNDEBUG)
if(BUILD_TESTING)
  add_test(NAME example_integrators COMMAND example_integrators)
endif()
if(USE_TORCH)
  casr_executable(example_abc_smc examples/abc_smc.cpp TORCH)
  target_include_directories(example_abc_smc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

# Lotka--Volterra
casr_executable(lv_prepare_data          src/lv/inference/lv_prepare_data.cpp)
casr_executable(lv_calibrate_gaussian    src/lv/inference/lv_calibrate_gaussian.cpp TORCH)
casr_executable(lv_calibrate_tau_cached  src/lv/inference/lv_calibrate_tau_cached.cpp TORCH)
casr_executable(lv_guided_abc_smc        src/lv/inference/lv_guided_abc_smc.cpp TORCH)
casr_executable(abc_experiment           src/lv/inference/abc_experiment.cpp TORCH)

# Repressilator
casr_executable(repressilator_prepare_data       src/repressilator/inference/repressilator_prepare_data.cpp)
casr_executable(rep_prepare_data_K20             src/repressilator/inference/rep_prepare_data_K20.cpp)
casr_executable(rep_calibrate_gaussian           src/repressilator/inference/rep_calibrate_gaussian.cpp TORCH)
casr_executable(rep_calibrate_tau                src/repressilator/inference/rep_calibrate_tau.cpp TORCH)
casr_executable(rep_guided_abc_smc               src/repressilator/inference/rep_guided_abc_smc.cpp TORCH)
casr_executable(repressilator_abc_experiment     src/repressilator/inference/repressilator_abc_experiment.cpp TORCH)
casr_executable(repressilator_summary_stability  src/repressilator/inference/repressilator_summary_stability.cpp TORCH)

# NF-kappa-B
casr_executable(nfkb_prepare_full11_data  src/nfkb/inference/nfkb_prepare_full11_data.cpp)
casr_executable(nfkb_calibrate_gaussian   src/nfkb/inference/nfkb_calibrate_gaussian.cpp TORCH)
casr_executable(nfkb_calibrate_tau        src/nfkb/inference/nfkb_calibrate_tau.cpp TORCH)
casr_executable(nfkb_guided_abc_smc       src/nfkb/inference/nfkb_guided_abc_smc.cpp TORCH)
casr_executable(nfkb_abc_experiment       src/nfkb/inference/nfkb_abc_experiment.cpp TORCH)
casr_executable(nfkb_summary_stability    src/nfkb/inference/nfkb_summary_stability.cpp TORCH)

# Stochastic Hodgkin--Huxley (hand-written summaries; no libtorch)
casr_executable(generate_hh_observed          src/hh/generate_hh_observed.cpp)
casr_executable(hh_compare                    src/hh/hh_compare.cpp)
casr_executable(hh_prepare_summary_data       src/hh/hh_prepare_summary_data.cpp)
casr_executable(hh_calibrate_summary_gaussian src/hh/hh_calibrate_summary_gaussian.cpp)
casr_executable(hh_guided_abc_smc             src/hh/hh_guided_abc_smc.cpp)
