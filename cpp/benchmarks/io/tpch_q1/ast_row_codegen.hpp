/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
// Shared AST program for both the coordinated decoder and cuDF reduce_udf backend.
#include "jit/row_ir.hpp"

#include <cudf/ast/expressions.hpp>

#include <array>
#include <stdexcept>
#include <string>
namespace q1_ast_codegen {
using Expr = std::reference_wrapper<cudf::ast::expression const>;
// Schema-only column views: no decoded column allocation or transform launch.
// Constants are bound scalar arguments, folded when the callback is LTO-linked.
std::pair<std::string, std::string> lower(std::span<Expr const> roots,
                                          std::string name,
                                          std::string outputs)
{
  std::vector<cudf::column_view> cols(
    7, cudf::column_view{cudf::data_type{cudf::type_id::INT64}, 0, nullptr, nullptr, 0});
  auto a =
    cudf::detail::row_ir::ast_converter::compute_table(cudf::detail::row_ir::target::CUDA,
                                                       roots,
                                                       {},
                                                       cudf::table_view{cols},
                                                       {},
                                                       name,
                                                       cudf::get_default_stream(),
                                                       cudf::get_current_device_resource_ref());
  if (a.is_null_aware != cudf::null_aware::NO) throw std::runtime_error("unexpected nullable AST");
  std::array<char const*, 7> args{"q", "p", "d", "t", "day", "int64_t(10471)", "int64_t(100)"};
  std::string call = name + "(" + outputs;
  for (auto i : a.input_column_indices) {
    if (!i) throw std::runtime_error("unbound AST scalar");
    call += ",";
    call += args.at(*i);
  }
  return {a.udf, call + ")"};
}
std::string callbacks()
{
  cudf::ast::tree tree;
  auto col    = [&](int i) -> auto const& { return tree.emplace<cudf::ast::column_reference>(i); };
  using Op    = cudf::ast::ast_operator;
  auto binary = [&](Op op, auto const& a, auto const& b) -> auto const& {
    return tree.emplace<cudf::ast::operation>(op, a, b);
  };
  auto fp = [&](auto const& a) -> auto const& {
    return tree.emplace<cudf::ast::operation>(Op::CAST_TO_FLOAT64, a);
  };
  auto const& p          = col(1);
  auto const& d          = col(2);
  auto const& t          = col(3);
  auto const& day        = col(4);
  auto const& cutoff     = col(5);
  auto const& hundred    = col(6);
  auto const& predicate  = binary(Op::LESS_EQUAL, day, cutoff);
  auto const& discounted = binary(Op::MUL, fp(p), fp(binary(Op::SUB, hundred, d)));
  auto const& charge     = binary(Op::MUL, discounted, fp(binary(Op::ADD, hundred, t)));
  std::array<Expr, 1> filters{predicate};
  std::array<Expr, 2> products{discounted, charge};
  auto [filter_code, filter_call] = lower(filters, "q1_filter_expr", "selected");
  auto [update_code, update_call] = lower(products, "q1_products_expr", "&discounted,&charge");
  // Same value-only filter/update ABI as reduce_udf. State remains the existing compact state.
  return std::string("#include <cudf/detail/row_ir/opcode.hpp>\n") + filter_code + "\n" +
         update_code + R"(
extern "C" __device__ cudf::errc q1_ast_filter(bool* selected,int64_t day) {
 return )" +
         filter_call + R"(;
}
extern "C" __device__ cudf::errc q1_ast_update(
 int64_t* sq,int64_t* sp,double* sd,double* sc,int64_t* sdisc,uint64_t* count,
 int64_t q,int64_t p,int64_t d,int64_t t) {
 double discounted{},charge{};
 auto status=)" +
         update_call + R"(;
 if(status!=cudf::errc::SUCCESS)return status;
 *sq+=q;*sp+=p;*sdisc+=d;++*count;
 // Explicit rounding prevents contraction with the generated row products.
 *sd=__dadd_rn(*sd,discounted);*sc=__dadd_rn(*sc,charge);
 return cudf::errc::SUCCESS;
}
)";
}
}  // namespace q1_ast_codegen
