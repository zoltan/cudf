# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

cmake_minimum_required(VERSION 4.3)
project(tpch_q1_parquet LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(rmm CONFIG REQUIRED HINTS "${cudf_DIR}/_deps/rmm-build")
find_package(cudf CONFIG REQUIRED)
get_filename_component(CUDF_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
add_executable(tpch_q1_pipeline pipeline.cpp q1.cpp q1_lto.cpp)
target_compile_features(tpch_q1_pipeline PRIVATE cxx_std_20)
target_include_directories(tpch_q1_pipeline PRIVATE "${CUDF_SOURCE_ROOT}/cpp/src" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(tpch_q1_pipeline PRIVATE cudf::cudf CUDA::cudart nvtx3::nvtx3-cpp Threads::Threads)
