#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: $0 Q1_PARQUET_DIRECTORY_OR_FILE" >&2
  exit 2
fi
bench=$(cd -- "$(dirname -- "$0")" && pwd)
export Q1_LTO=1 Q1_NATIVE_SCALED=1
export LIBCUDF_PARQUET_NZ_MAP=1
export PROBE_POOL_BYTES=${PROBE_POOL_BYTES:-51539607552}
if [[ -n ${CUDF_LIBRARY_DIR:-} ]]; then
  export LD_LIBRARY_PATH="$CUDF_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "${Q1_BUILD_DIR:-$bench/build}/tpch_q1_pipeline" "$1" \
  "${RG_BATCH:-32}" "${LANES:-4}" "${PASSES:-6}" "${MAX_FILES:-0}" \
  "${DICT_OUTPUT:-1}" "${VERIFY:-0}" "${INPUT_MODE:-device}" cudf_pipeline 1
