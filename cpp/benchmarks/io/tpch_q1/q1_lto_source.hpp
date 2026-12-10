/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Scalar reduction callbacks and canonical-type adapter for the shared Q1 AST.
inline constexpr char q1_lto_source[] = R"Q1LTO(
#include <cudf/errc.hpp>
#include <cudf/strings/string_view.cuh>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
using cuda::std::uint64_t;
using cuda::std::uint32_t;
using cuda::std::int32_t;
using cudf::errc;
__device__ double real(uint64_t x) { return cuda::std::bit_cast<double>(x); }
__device__ uint64_t bits(double x) { return cuda::std::bit_cast<uint64_t>(x); }
extern "C" __device__ errc q1_date_filter(bool* selected, uint32_t date) {
  return q1_ast_filter(selected,int64_t(cuda::std::bit_cast<int32_t>(date)));
}

extern "C" __device__ errc q1_init(uint64_t* s0, uint64_t* s1, uint64_t* s2, uint64_t* s3, uint64_t* s4, uint64_t* s5, uint64_t* s6, uint64_t* s7, uint64_t* s8, uint64_t* s9, uint64_t* s10, uint64_t* s11, uint64_t* s12, uint64_t* s13, uint64_t* s14, uint64_t* s15, uint64_t* s16, uint64_t* s17, uint64_t* s18, uint64_t* s19, uint64_t* s20, uint64_t* s21, uint64_t* s22, uint64_t* s23, uint64_t* s24, uint64_t* s25, uint64_t* s26, uint64_t* s27, uint64_t* s28, uint64_t* s29, uint64_t* s30, uint64_t* s31, uint64_t* s32, uint64_t* s33, uint64_t* s34, uint64_t* s35) {
  *s0 = 0;
  *s1 = 0;
  *s2 = 0;
  *s3 = 0;
  *s4 = 0;
  *s5 = 0;
  *s6 = 0;
  *s7 = 0;
  *s8 = 0;
  *s9 = 0;
  *s10 = 0;
  *s11 = 0;
  *s12 = 0;
  *s13 = 0;
  *s14 = 0;
  *s15 = 0;
  *s16 = 0;
  *s17 = 0;
  *s18 = 0;
  *s19 = 0;
  *s20 = 0;
  *s21 = 0;
  *s22 = 0;
  *s23 = 0;
  *s24 = 0;
  *s25 = 0;
  *s26 = 0;
  *s27 = 0;
  *s28 = 0;
  *s29 = 0;
  *s30 = 0;
  *s31 = 0;
  *s32 = 0;
  *s33 = 0;
  *s34 = 0;
  *s35 = 0;
  return errc::SUCCESS;
}

extern "C" __device__ errc q1_finalize(uint64_t* out0, uint64_t* out1, uint64_t* out2, uint64_t* out3, uint64_t* out4, uint64_t* out5, uint64_t* out6, uint64_t* out7, uint64_t* out8, uint64_t* out9, uint64_t* out10, uint64_t* out11, uint64_t* out12, uint64_t* out13, uint64_t* out14, uint64_t* out15, uint64_t* out16, uint64_t* out17, uint64_t* out18, uint64_t* out19, uint64_t* out20, uint64_t* out21, uint64_t* out22, uint64_t* out23, uint64_t* out24, uint64_t* out25, uint64_t* out26, uint64_t* out27, uint64_t* out28, uint64_t* out29, uint64_t* out30, uint64_t* out31, uint64_t* out32, uint64_t* out33, uint64_t* out34, uint64_t* out35, uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3, uint64_t v4, uint64_t v5, uint64_t v6, uint64_t v7, uint64_t v8, uint64_t v9, uint64_t v10, uint64_t v11, uint64_t v12, uint64_t v13, uint64_t v14, uint64_t v15, uint64_t v16, uint64_t v17, uint64_t v18, uint64_t v19, uint64_t v20, uint64_t v21, uint64_t v22, uint64_t v23, uint64_t v24, uint64_t v25, uint64_t v26, uint64_t v27, uint64_t v28, uint64_t v29, uint64_t v30, uint64_t v31, uint64_t v32, uint64_t v33, uint64_t v34, uint64_t v35) {
  *out0 = v0;
  *out1 = v1;
  *out2 = v2;
  *out3 = v3;
  *out4 = v4;
  *out5 = v5;
  *out6 = v6;
  *out7 = v7;
  *out8 = v8;
  *out9 = v9;
  *out10 = v10;
  *out11 = v11;
  *out12 = v12;
  *out13 = v13;
  *out14 = v14;
  *out15 = v15;
  *out16 = v16;
  *out17 = v17;
  *out18 = v18;
  *out19 = v19;
  *out20 = v20;
  *out21 = v21;
  *out22 = v22;
  *out23 = v23;
  *out24 = v24;
  *out25 = v25;
  *out26 = v26;
  *out27 = v27;
  *out28 = v28;
  *out29 = v29;
  *out30 = v30;
  *out31 = v31;
  *out32 = v32;
  *out33 = v33;
  *out34 = v34;
  *out35 = v35;
  return errc::SUCCESS;
}

extern "C" __device__ errc q1_scaled_merge(uint64_t* s0, uint64_t* s1, uint64_t* s2, uint64_t* s3, uint64_t* s4, uint64_t* s5, uint64_t* s6, uint64_t* s7, uint64_t* s8, uint64_t* s9, uint64_t* s10, uint64_t* s11, uint64_t* s12, uint64_t* s13, uint64_t* s14, uint64_t* s15, uint64_t* s16, uint64_t* s17, uint64_t* s18, uint64_t* s19, uint64_t* s20, uint64_t* s21, uint64_t* s22, uint64_t* s23, uint64_t* s24, uint64_t* s25, uint64_t* s26, uint64_t* s27, uint64_t* s28, uint64_t* s29, uint64_t* s30, uint64_t* s31, uint64_t* s32, uint64_t* s33, uint64_t* s34, uint64_t* s35, uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3, uint64_t v4, uint64_t v5, uint64_t v6, uint64_t v7, uint64_t v8, uint64_t v9, uint64_t v10, uint64_t v11, uint64_t v12, uint64_t v13, uint64_t v14, uint64_t v15, uint64_t v16, uint64_t v17, uint64_t v18, uint64_t v19, uint64_t v20, uint64_t v21, uint64_t v22, uint64_t v23, uint64_t v24, uint64_t v25, uint64_t v26, uint64_t v27, uint64_t v28, uint64_t v29, uint64_t v30, uint64_t v31, uint64_t v32, uint64_t v33, uint64_t v34, uint64_t v35) {
  *s0 = *s0 + v0;
  *s1 = *s1 + v1;
  *s2 = bits(__dadd_rn(real(*s2), real(v2)));
  *s3 = bits(__dadd_rn(real(*s3), real(v3)));
  *s4 = *s4 + v4;
  *s5 = *s5 + v5;
  *s6 = *s6 + v6;
  *s7 = *s7 + v7;
  *s8 = bits(__dadd_rn(real(*s8), real(v8)));
  *s9 = bits(__dadd_rn(real(*s9), real(v9)));
  *s10 = *s10 + v10;
  *s11 = *s11 + v11;
  *s12 = *s12 + v12;
  *s13 = *s13 + v13;
  *s14 = bits(__dadd_rn(real(*s14), real(v14)));
  *s15 = bits(__dadd_rn(real(*s15), real(v15)));
  *s16 = *s16 + v16;
  *s17 = *s17 + v17;
  *s18 = *s18 + v18;
  *s19 = *s19 + v19;
  *s20 = bits(__dadd_rn(real(*s20), real(v20)));
  *s21 = bits(__dadd_rn(real(*s21), real(v21)));
  *s22 = *s22 + v22;
  *s23 = *s23 + v23;
  *s24 = *s24 + v24;
  *s25 = *s25 + v25;
  *s26 = bits(__dadd_rn(real(*s26), real(v26)));
  *s27 = bits(__dadd_rn(real(*s27), real(v27)));
  *s28 = *s28 + v28;
  *s29 = *s29 + v29;
  *s30 = *s30 + v30;
  *s31 = *s31 + v31;
  *s32 = bits(__dadd_rn(real(*s32), real(v32)));
  *s33 = bits(__dadd_rn(real(*s33), real(v33)));
  *s34 = *s34 + v34;
  *s35 = *s35 + v35;
  return errc::SUCCESS;
}

__device__ errc q1_update_group(uint64_t* sq,uint64_t* sp,uint64_t* sd,uint64_t* sc,uint64_t* sdisc,uint64_t* count,uint32_t q,uint32_t p,uint32_t d,uint32_t t) {
 int64_t qty=cuda::std::bit_cast<int64_t>(*sq),price=cuda::std::bit_cast<int64_t>(*sp),disc=cuda::std::bit_cast<int64_t>(*sdisc);
 double discounted=real(*sd),charge=real(*sc);
 auto status=q1_ast_update(&qty,&price,&discounted,&charge,&disc,count,
   int64_t(cuda::std::bit_cast<int32_t>(q)),int64_t(cuda::std::bit_cast<int32_t>(p)),
   int64_t(cuda::std::bit_cast<int32_t>(d)),int64_t(cuda::std::bit_cast<int32_t>(t)));
 *sq=cuda::std::bit_cast<uint64_t>(qty);*sp=cuda::std::bit_cast<uint64_t>(price);*sdisc=cuda::std::bit_cast<uint64_t>(disc);
 *sd=bits(discounted);*sc=bits(charge);return status;
}

extern "C" __device__ errc q1_scaled_update(uint64_t* s0, uint64_t* s1, uint64_t* s2, uint64_t* s3, uint64_t* s4, uint64_t* s5, uint64_t* s6, uint64_t* s7, uint64_t* s8, uint64_t* s9, uint64_t* s10, uint64_t* s11, uint64_t* s12, uint64_t* s13, uint64_t* s14, uint64_t* s15, uint64_t* s16, uint64_t* s17, uint64_t* s18, uint64_t* s19, uint64_t* s20, uint64_t* s21, uint64_t* s22, uint64_t* s23, uint64_t* s24, uint64_t* s25, uint64_t* s26, uint64_t* s27, uint64_t* s28, uint64_t* s29, uint64_t* s30, uint64_t* s31, uint64_t* s32, uint64_t* s33, uint64_t* s34, uint64_t* s35, uint32_t qty, uint32_t price, uint32_t disc, uint32_t tax, cudf::string_view rf, cudf::string_view ls) {
  if (rf.size_bytes() != 1 || ls.size_bytes() != 1) return errc::USER_RESERVED_BEGIN;
  int r = rf.data()[0] == 'A' ? 0 : rf.data()[0] == 'N' ? 1 : rf.data()[0] == 'R' ? 2 : -1;
  int s = ls.data()[0] == 'F' ? 0 : ls.data()[0] == 'O' ? 1 : -1;
  if (r < 0 || s < 0) return errc::USER_RESERVED_BEGIN;
  switch (r * 2 + s) {
  case 0: return q1_update_group(s0,s1,s2,s3,s4,s5,qty,price,disc,tax);
  case 1: return q1_update_group(s6,s7,s8,s9,s10,s11,qty,price,disc,tax);
  case 2: return q1_update_group(s12,s13,s14,s15,s16,s17,qty,price,disc,tax);
  case 3: return q1_update_group(s18,s19,s20,s21,s22,s23,qty,price,disc,tax);
  case 4: return q1_update_group(s24,s25,s26,s27,s28,s29,qty,price,disc,tax);
  case 5: return q1_update_group(s30,s31,s32,s33,s34,s35,qty,price,disc,tax);
  }
  return errc::USER_RESERVED_BEGIN;
}
)Q1LTO";
