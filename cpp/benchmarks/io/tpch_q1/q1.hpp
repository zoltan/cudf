/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iosfwd>
#include <vector>

namespace q1 {
// TPC-H's non-null FLOAT64/date32 input, with A/N/R and F/O flag domains.
// Sums: quantity, base price, discounted price, charge, discount.
struct Group {
  double sums[5]{};
  unsigned long long count{};
};
using Partial = std::array<Group, 6>;
struct Row {
  char returnflag, linestatus;
  Group group;
  double avg_qty, avg_price, avg_disc;
};
void validate_schema(cudf::table_view table);
int group_index(char returnflag, char linestatus);
void merge(Partial& target, Partial const& source);
std::vector<Row> finalize(Partial const& partial);
void print_result(std::ostream& output, int pass, std::vector<Row> const& rows);
Partial cudf_batch(cudf::table_view input, cudaStream_t stream);
// Ordinary cuDF operations; returns STRING keys, five FLOAT64 sums and an INT64 count.
std::unique_ptr<cudf::table> cudf_batch_device(cudf::table_view input, cudaStream_t stream);
// Concatenate the small partial tables and merge them on GPU before downloading the final result.
Partial cudf_merge_device(std::vector<cudf::table_view> const& partials, cudaStream_t stream);

bool lto_enabled();
void set_lto_enabled(bool enabled);
std::unique_ptr<cudf::table> lto_batch_device(cudf::table_view input, cudaStream_t stream);
Partial lto_merge_device(std::vector<cudf::table_view> const& partials, cudaStream_t stream);
}  // namespace q1
