/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ast_row_codegen.hpp"
#include "q1.hpp"
#include "q1_lto_source.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/reduction.hpp>
#include <cudf/udf.hpp>

#include <nvtx3/nvtx3.hpp>

#include <atomic>
#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace q1 {
namespace {
std::atomic<bool>& lto_flag()
{
  static std::atomic<bool> enabled{std::getenv("Q1_LTO") != nullptr};
  return enabled;
}
void check(cudaError_t e)
{
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
std::vector<cudf::data_type> state_types()
{
  std::vector<cudf::data_type> types;
  for (int group = 0; group < 6; ++group)
    for (int field = 0; field < 6; ++field) {
      bool integer = field == 5 || field == 0 || field == 1 || field == 4;
      types.emplace_back(integer ? cudf::type_id::INT64 : cudf::type_id::FLOAT64);
    }
  return types;
}
cudf::reduce_udf operation(bool merge)
{
  // Static storage owns the IR throughout all concurrent lane calls.
  static auto source = q1_ast_codegen::callbacks() + q1_lto_source;
  static auto owner  = cudf::compile_cuda_to_lto_ir(source.c_str(), {}, {}, {}, false);
  static std::array<cudf::lto_fragment, 1> fragments{owner.view()};
  auto update  = "q1_scaled_update";
  auto combine = "q1_scaled_merge";
  return {.fragments     = fragments,
          .init          = "q1_init",
          .update        = merge ? combine : update,
          .merge         = combine,
          .finalize      = "q1_finalize",
          .filter        = merge ? "" : "q1_date_filter",
          .is_null_aware = cudf::null_aware::NO};
}
}  // namespace

bool lto_enabled() { return lto_flag().load(std::memory_order_acquire); }
void set_lto_enabled(bool enabled) { lto_flag().store(enabled, std::memory_order_release); }

std::unique_ptr<cudf::table> lto_batch_device(cudf::table_view input, cudaStream_t raw_stream)
{
  nvtx3::scoped_range range{"q1.lto_reduce"};
  {
    if (input.num_columns() != 7) throw std::runtime_error("scaled LTO Q1 needs seven columns");
    for (auto col : input)
      if (col.has_nulls()) throw std::runtime_error("LTO Q1 requires non-null input");
    for (int c = 0; c < 4; ++c)
      if (input.column(c).type().id() != cudf::type_id::INT32)
        throw std::runtime_error("scaled LTO Q1 numeric columns must be INT32");
    if (input.column(6).type().id() != cudf::type_id::TIMESTAMP_DAYS)
      throw std::runtime_error("LTO Q1 requires date32");
    for (int c : {4, 5})
      if (input.column(c).type().id() != cudf::type_id::STRING &&
          input.column(c).type().id() != cudf::type_id::DICTIONARY32)
        throw std::runtime_error("LTO Q1 flags require STRING or DICTIONARY32");
  }
  std::vector<cudf::reduce_input> inputs;
  for (int c = 0; c < 6; ++c)
    inputs.emplace_back(input.column(c));
  cudf::reduce_input filter_inputs[]{input.column(6)};
  auto types   = state_types();
  auto columns = cudf::reduce(
    operation(false), inputs, types, types, filter_inputs, cuda::stream_ref{raw_stream});
  return std::make_unique<cudf::table>(std::move(columns));
}

Partial lto_merge_device(std::vector<cudf::table_view> const& partials, cudaStream_t raw_stream)
{
  nvtx3::scoped_range range{"q1.lto_final_merge"};
  Partial result{};
  if (partials.empty()) return result;
  auto stream      = cuda::stream_ref{raw_stream};
  auto combined    = cudf::concatenate(partials, stream);
  int const fields = 36;
  if (combined->num_columns() != fields) throw std::runtime_error("LTO Q1 partial schema mismatch");
  std::vector<cudf::reduce_input> inputs;
  for (auto col : combined->view())
    inputs.emplace_back(col);
  auto types   = state_types();
  auto columns = cudf::reduce(operation(true), inputs, types, types, {}, stream);
  std::array<uint64_t, 37> host{};
  for (int i = 0; i < fields; ++i)
    check(cudaMemcpyAsync(
      &host[i], columns[i]->view().head(), sizeof(uint64_t), cudaMemcpyDefault, raw_stream));
  check(cudaStreamSynchronize(raw_stream));
  double const divisors[]{1., 100., 10000., 1000000., 100.};
  for (int g = 0; g < 6; ++g) {
    result[g].count = host[g * 6 + 5];
    for (int f = 0; f < 5; ++f) {
      auto raw          = host[g * 6 + f];
      result[g].sums[f] = (f == 0 || f == 1 || f == 4) ? double(std::bit_cast<int64_t>(raw))
                                                       : std::bit_cast<double>(raw);
      result[g].sums[f] /= divisors[f];
    }
  }
  return result;
}
}  // namespace q1
