/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "q1.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <nvtx3/nvToolsExt.h>

#include <cstdlib>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace q1 {
namespace {
struct PhaseRange {
  explicit PhaseRange(char const* name) { nvtxRangePushA(name); }
  void next(char const* name)
  {
    nvtxRangePop();
    nvtxRangePushA(name);
  }
  ~PhaseRange() { nvtxRangePop(); }
};
void check(cudaError_t e)
{
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
std::vector<T> download(cudf::column_view column, cudaStream_t stream)
{
  std::vector<T> output(column.size());
  check(cudaMemcpyAsync(
    output.data(), column.data<T>(), output.size() * sizeof(T), cudaMemcpyDefault, stream));
  check(cudaStreamSynchronize(stream));
  return output;
}
std::vector<char> flags(cudf::column_view column, cudaStream_t stream)
{
  std::unique_ptr<cudf::column> decoded;
  if (column.type().id() == cudf::type_id::DICTIONARY32) {
    decoded =
      cudf::dictionary::decode(cudf::dictionary_column_view{column}, cuda::stream_ref{stream});
    column = decoded->view();
  }
  cudf::strings_column_view strings(column);
  auto offsets = download<int32_t>(strings.offsets(), stream);
  std::vector<char> chars(offsets.back());
  check(cudaMemcpyAsync(chars.data(),
                        strings.chars_begin(cuda::stream_ref{stream}),
                        chars.size(),
                        cudaMemcpyDefault,
                        stream));
  check(cudaStreamSynchronize(stream));
  std::vector<char> result(column.size());
  for (int i = 0; i < column.size(); ++i) {
    if (offsets[i + 1] - offsets[i] != 1)
      throw std::runtime_error("Q1 requires single-character TPC-H flags");
    result[i] = chars[offsets[i]];
  }
  return result;
}
}  // namespace
void validate_schema(cudf::table_view table)
{
  if (table.num_columns() != 7) throw std::runtime_error("Q1 needs seven columns");
  for (auto col : table)
    if (col.has_nulls()) throw std::runtime_error("This TPC-H Q1 consumer requires non-null input");
  for (int i = 0; i < 4; ++i)
    if (table.column(i).type().id() != cudf::type_id::FLOAT64)
      throw std::runtime_error("Q1 numeric columns must be FLOAT64");
  if (table.column(6).type().id() != cudf::type_id::TIMESTAMP_DAYS)
    throw std::runtime_error("Q1 shipdate must be date32");
  for (int i : {4, 5})
    if (table.column(i).type().id() != cudf::type_id::STRING &&
        table.column(i).type().id() != cudf::type_id::DICTIONARY32)
      throw std::runtime_error("Q1 flags must be STRING or DICTIONARY32");
}
int group_index(char r, char s)
{
  int a = r == 'A' ? 0 : r == 'N' ? 1 : r == 'R' ? 2 : -1;
  int b = s == 'F' ? 0 : s == 'O' ? 1 : -1;
  if (a < 0 || b < 0) throw std::runtime_error("Unexpected TPC-H flag value");
  return a * 2 + b;
}
void merge(Partial& target, Partial const& source)
{
  for (int g = 0; g < 6; ++g) {
    for (int v = 0; v < 5; ++v)
      target[g].sums[v] += source[g].sums[v];
    target[g].count += source[g].count;
  }
}
std::vector<Row> finalize(Partial const& partial)
{
  std::vector<Row> rows;
  // Canonical character order implements ORDER BY returnflag, linestatus.
  for (int g = 0; g < 6; ++g)
    if (partial[g].count) {
      auto const& p = partial[g];
      rows.push_back({"ANR"[g / 2],
                      "FO"[g % 2],
                      p,
                      p.sums[0] / p.count,
                      p.sums[1] / p.count,
                      p.sums[4] / p.count});
    }
  return rows;
}
void print_result(std::ostream& output, int pass, std::vector<Row> const& rows)
{
  auto precision = output.precision();
  output << std::setprecision(17) << "{\"event\":\"q1_result\",\"pass\":" << pass
         << ",\"groups\":[";
  bool first = true;
  for (auto const& row : rows) {
    if (!first) output << ',';
    first = false;
    output << "{\"l_returnflag\":\"" << row.returnflag << "\",\"l_linestatus\":\"" << row.linestatus
           << "\",\"sum_qty\":" << row.group.sums[0] << ",\"sum_base_price\":" << row.group.sums[1]
           << ",\"sum_disc_price\":" << row.group.sums[2] << ",\"sum_charge\":" << row.group.sums[3]
           << ",\"avg_qty\":" << row.avg_qty << ",\"avg_price\":" << row.avg_price
           << ",\"avg_disc\":" << row.avg_disc << ",\"count_order\":" << row.group.count << '}';
  }
  output << "]}" << std::endl << std::setprecision(precision);
}
Partial cudf_batch(cudf::table_view input, cudaStream_t raw_stream)
{
  validate_schema(input);
  auto stream = cuda::stream_ref{raw_stream};
  auto cutoff = cudf::timestamp_scalar<cudf::timestamp_D>{
    cudf::timestamp_D{cudf::duration_D{10471}}, true, stream};
  auto mask     = cudf::binary_operation(input.column(6),
                                     cutoff,
                                     cudf::binary_operator::LESS_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8},
                                     stream);
  auto selected = cudf::apply_retention_mask(input, mask->view(), stream);
  auto table    = selected->view();
  Partial output{};
  if (!table.num_rows()) return output;
  auto one  = cudf::numeric_scalar<double>{1.0, true, stream};
  auto type = cudf::data_type{cudf::type_id::FLOAT64};
  auto remaining =
    cudf::binary_operation(one, table.column(2), cudf::binary_operator::SUB, type, stream);
  auto disc_price = cudf::binary_operation(
    table.column(1), remaining->view(), cudf::binary_operator::MUL, type, stream);
  auto with_tax =
    cudf::binary_operation(one, table.column(3), cudf::binary_operator::ADD, type, stream);
  auto charge = cudf::binary_operation(
    disc_price->view(), with_tax->view(), cudf::binary_operator::MUL, type, stream);
  cudf::groupby::groupby groupby(cudf::table_view{{table.column(4), table.column(5)}});
  std::vector<cudf::groupby::aggregation_request> requests;
  for (auto col :
       {table.column(0), table.column(1), disc_price->view(), charge->view(), table.column(2)}) {
    cudf::groupby::aggregation_request request;
    request.values = col;
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    requests.push_back(std::move(request));
  }
  requests[0].aggregations.push_back(
    cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
  auto [keys, results] = groupby.aggregate(requests, stream);
  auto rf              = flags(keys->view().column(0), raw_stream),
       ls              = flags(keys->view().column(1), raw_stream);
  std::vector<double> sums[5];
  for (int v = 0; v < 5; ++v)
    sums[v] = download<double>(results[v].results[0]->view(), raw_stream);
  auto counts = download<cudf::size_type>(results[0].results[1]->view(), raw_stream);
  for (size_t i = 0; i < rf.size(); ++i) {
    auto& group = output[group_index(rf[i], ls[i])];
    for (int v = 0; v < 5; ++v)
      group.sums[v] += sums[v][i];
    group.count += counts[i];
  }
  return output;
}

// Explicit scaled-input experiment: quantity is integral; price/discount/tax have
// divisor 100. Products are FLOAT64, avoiding integer SUM overflow. Scaling only
// the tiny partials changes floating-point evaluation order, so validate against
// the independent Q1 reference rather than claiming bitwise identical arithmetic.
std::unique_ptr<cudf::table> cudf_scaled_batch_device(cudf::table_view input,
                                                      cudaStream_t raw_stream)
{
  if (input.num_columns() != 7) throw std::runtime_error("scaled Q1 needs seven columns");
  for (auto col : input)
    if (col.has_nulls()) throw std::runtime_error("scaled Q1 requires non-null input");
  for (int c = 0; c < 4; ++c)
    if (input.column(c).type().id() != cudf::type_id::INT32)
      throw std::runtime_error("scaled Q1 numeric columns must be INT32");
  if (input.column(6).type().id() != cudf::type_id::TIMESTAMP_DAYS)
    throw std::runtime_error("scaled Q1 requires date32");
  auto stream = cuda::stream_ref{raw_stream};
  PhaseRange phase{"q1.predicate"};
  auto cutoff = cudf::timestamp_scalar<cudf::timestamp_D>{
    cudf::timestamp_D{cudf::duration_D{10471}}, true, stream};
  auto mask = cudf::binary_operation(input.column(6),
                                     cutoff,
                                     cudf::binary_operator::LESS_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8},
                                     stream);
  phase.next("q1.compact");
  auto selected = cudf::apply_retention_mask(input, mask->view(), stream);
  auto table    = selected->view();
  if (!table.num_rows()) return nullptr;
  phase.next("q1.arithmetic");
  auto hundred = cudf::numeric_scalar<int32_t>{100, true, stream};
  auto integer = cudf::data_type{cudf::type_id::INT32};
  auto real    = cudf::data_type{cudf::type_id::FLOAT64};
  auto remaining =
    cudf::binary_operation(hundred, table.column(2), cudf::binary_operator::SUB, integer, stream);
  auto disc_price = cudf::binary_operation(
    table.column(1), remaining->view(), cudf::binary_operator::MUL, real, stream);
  auto with_tax =
    cudf::binary_operation(hundred, table.column(3), cudf::binary_operator::ADD, integer, stream);
  auto charge = cudf::binary_operation(
    disc_price->view(), with_tax->view(), cudf::binary_operator::MUL, real, stream);
  phase.next("q1.groupby");
  cudf::groupby::groupby groupby(cudf::table_view{{table.column(4), table.column(5)}});
  std::vector<cudf::groupby::aggregation_request> requests;
  for (auto col :
       {table.column(0), table.column(1), disc_price->view(), charge->view(), table.column(2)}) {
    cudf::groupby::aggregation_request request;
    request.values = col;
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    requests.push_back(std::move(request));
  }
  requests[0].aggregations.push_back(
    cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
  auto [keys, results] = groupby.aggregate(requests, stream);
  phase.next("q1.partial_output");
  auto columns = keys->release();
  for (auto& key : columns)
    if (key->type().id() == cudf::type_id::DICTIONARY32)
      key = cudf::dictionary::decode(cudf::dictionary_column_view{key->view()}, stream);
  double const divisors[]{1.0, 100.0, 10000.0, 1000000.0, 100.0};
  for (int v = 0; v < 5; ++v) {
    auto divisor = cudf::numeric_scalar<double>{divisors[v], true, stream};
    columns.push_back(cudf::binary_operation(
      results[v].results[0]->view(), divisor, cudf::binary_operator::DIV, real, stream));
  }
  columns.push_back(
    cudf::cast(results[0].results[1]->view(), cudf::data_type{cudf::type_id::INT64}, stream));
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<cudf::table> cudf_batch_device(cudf::table_view input, cudaStream_t raw_stream)
{
  if (lto_enabled()) return lto_batch_device(input, raw_stream);
  if (std::getenv("Q1_NATIVE_SCALED")) return cudf_scaled_batch_device(input, raw_stream);
  // Keep the original arithmetic and aggregation unchanged for a controlled comparison.
  validate_schema(input);
  auto stream = cuda::stream_ref{raw_stream};
  PhaseRange phase{"q1.predicate"};
  auto cutoff = cudf::timestamp_scalar<cudf::timestamp_D>{
    cudf::timestamp_D{cudf::duration_D{10471}}, true, stream};
  auto mask = cudf::binary_operation(input.column(6),
                                     cutoff,
                                     cudf::binary_operator::LESS_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8},
                                     stream);
  phase.next("q1.compact");
  auto selected = cudf::apply_retention_mask(input, mask->view(), stream);
  auto table    = selected->view();
  if (!table.num_rows()) return nullptr;
  phase.next("q1.arithmetic");
  auto one  = cudf::numeric_scalar<double>{1.0, true, stream};
  auto type = cudf::data_type{cudf::type_id::FLOAT64};
  auto remaining =
    cudf::binary_operation(one, table.column(2), cudf::binary_operator::SUB, type, stream);
  auto disc_price = cudf::binary_operation(
    table.column(1), remaining->view(), cudf::binary_operator::MUL, type, stream);
  auto with_tax =
    cudf::binary_operation(one, table.column(3), cudf::binary_operator::ADD, type, stream);
  auto charge = cudf::binary_operation(
    disc_price->view(), with_tax->view(), cudf::binary_operator::MUL, type, stream);
  phase.next("q1.groupby");
  cudf::groupby::groupby groupby(cudf::table_view{{table.column(4), table.column(5)}});
  std::vector<cudf::groupby::aggregation_request> requests;
  for (auto col :
       {table.column(0), table.column(1), disc_price->view(), charge->view(), table.column(2)}) {
    cudf::groupby::aggregation_request request;
    request.values = col;
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    requests.push_back(std::move(request));
  }
  requests[0].aggregations.push_back(
    cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
  auto [keys, results] = groupby.aggregate(requests, stream);
  phase.next("q1.partial_output");
  auto columns = keys->release();
  // Batch-local dictionary IDs are not comparable across batches. Decode only the few key rows.
  for (auto& key : columns)
    if (key->type().id() == cudf::type_id::DICTIONARY32)
      key = cudf::dictionary::decode(cudf::dictionary_column_view{key->view()}, stream);
  for (int v = 0; v < 5; ++v)
    columns.push_back(std::move(results[v].results[0]));
  columns.push_back(
    cudf::cast(results[0].results[1]->view(), cudf::data_type{cudf::type_id::INT64}, stream));
  return std::make_unique<cudf::table>(std::move(columns));
}

Partial cudf_merge_device(std::vector<cudf::table_view> const& partials, cudaStream_t raw_stream)
{
  if (lto_enabled()) return lto_merge_device(partials, raw_stream);
  Partial output{};
  if (partials.empty()) return output;
  auto stream   = cuda::stream_ref{raw_stream};
  auto combined = cudf::concatenate(partials, stream);
  auto table    = combined->view();
  cudf::groupby::groupby groupby(cudf::table_view{{table.column(0), table.column(1)}});
  std::vector<cudf::groupby::aggregation_request> requests;
  for (int col = 2; col < 8; ++col) {
    cudf::groupby::aggregation_request request;
    request.values = table.column(col);
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    requests.push_back(std::move(request));
  }
  auto [keys, results] = groupby.aggregate(requests, stream);
  auto rf              = flags(keys->view().column(0), raw_stream),
       ls              = flags(keys->view().column(1), raw_stream);
  std::vector<double> sums[5];
  for (int v = 0; v < 5; ++v)
    sums[v] = download<double>(results[v].results[0]->view(), raw_stream);
  auto counts = download<int64_t>(results[5].results[0]->view(), raw_stream);
  for (size_t i = 0; i < rf.size(); ++i) {
    auto& group = output[group_index(rf[i], ls[i])];
    for (int v = 0; v < 5; ++v)
      group.sums[v] = sums[v][i];
    group.count = counts[i];
  }
  return output;
}
}  // namespace q1
