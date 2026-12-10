# TPC-H Q1 Parquet pipeline

This standalone C++ benchmark composes cuDF's hybrid Parquet reader with its
LTO UDF-reduction kernels. It materializes row-group batches, runs partial Q1
aggregations on separate CUDA streams, retains partials on the GPU, and performs
the final merge with cuDF. It defines no CUDA kernels.

The default run uses GPU-resident encoded files. `INPUT_MODE=pinned` instead
retains the input in pinned host memory and includes H2D transfers in each scan.

## Dependency stack

This branch is based on upstream `main`,
`01d177cc42151cd987ae6e76c9d65e53dbf8d0f3`, with:

1. The hybrid-reader dictionary-output fix, independently available on
   [`fix/hybrid-scan-dictionary-output`](https://github.com/zoltan/cudf/tree/fix/hybrid-scan-dictionary-output).
2. A local adaptation of [NVIDIA/cudf#25037](https://github.com/NVIDIA/cudf/pull/25037)
   (Basit Ayantunde's scalar UDF reductions, recorded head
   `183a1e3de50b770349b79fb1365d837781b2b2f6`). The adaptation is a separate
   dependency commit; it is not an exact cherry-pick of the PR.
3. This application, including the shared AST-generated Q1 predicate/arithmetic.

AST/LTO compilation facilities are already in the base. No encoded-page API,
custom fused decoder, delta-reader optimization PR, or dictionary-transcode
optimization PR is required. The harness uses cuDF's private AST lowering header,
so build it from this checkout against the corresponding libcudf.

## Build

Build libcudf from this branch using the repository's normal CMake/development
environment. Then configure the standalone benchmark against that build:

```sh
bench=cpp/benchmarks/io/tpch_q1
cmake -S "$bench" -B "$bench/build" -GNinja \
  -DCMAKE_BUILD_TYPE=Release -Dcudf_DIR="$PWD/cpp/build"
cmake --build "$bench/build" --target tpch_q1_pipeline -j2
```

`cudf_DIR` must identify the directory containing the built `cudf-config.cmake`.
Use the same supported compiler/CUDA environment as libcudf; set
`CUDAToolkit_ROOT` or the normal CMake dependency paths if necessary. No fixed
container mounts or host paths are required by the benchmark.

## Input

Seven non-null columns, in this order:

| Column | Logical values stored in Parquet |
|---|---|
| `l_quantity` | INT32 quantity |
| `l_extendedprice` | INT32 cents |
| `l_discount` | INT32 hundredths |
| `l_tax` | INT32 hundredths |
| `l_returnflag`, `l_linestatus` | STRING, dictionary encoded |
| `l_shipdate` | DATE32 |

The measured input uses uncompressed V2 pages, `DELTA_BINARY_PACKED` for the five
numeric/date columns, and dictionary/RLE encoding for the flags. These are scaled
integers without DECIMAL annotations. The consumer promotes integer state to
64 bits and uses FLOAT64 discounted-price/charge sums. It is not an exact-DECIMAL
implementation or a TPC-H compliance claim.

To reproduce the encoding from the original FLOAT64 numeric-column Parquet files:

```sh
python -m pip install -r cpp/benchmarks/io/tpch_q1/requirements-input.txt
python cpp/benchmarks/io/tpch_q1/rewrite_input.py ORIGINAL_LINEITEM_DIR Q1_INPUT_DIR
```

The converter checks INT32 bounds, bit-exact reconstruction of the original
FLOAT64 numeric values, and decoded output equality. It preserves row groups,
uses at most 65,536 rows per page, and refuses to overwrite existing filenames.
Parquet input data is not included in the repository.

## Run and check

```sh
cpp/benchmarks/io/tpch_q1/run.sh Q1_INPUT_DIR > q1.jsonl
python cpp/benchmarks/io/tpch_q1/check_q1.py \
  cpp/benchmarks/io/tpch_q1/results/sf1000-reference.jsonl q1.jsonl
```

The included reference is for the specific complete SF1000 dataset used in the
recorded measurements. Use an independent reference for other datasets.

Defaults are 32 row groups per batch, four lanes, six scans, dictionary output,
and a 48 GiB initial GPU memory pool. The full resident SF1000 workload was tested
on a 96 GiB RTX PRO 6000 Blackwell Server Edition. For a small correctness run:

```sh
MAX_FILES=1 LANES=2 PASSES=2 PROBE_POOL_BYTES=4294967296 VERIFY=2 \
  cpp/benchmarks/io/tpch_q1/run.sh Q1_INPUT_DIR > small.jsonl
```

`VERIFY=1` compares decoded values with `read_parquet`; `VERIFY=2` additionally
alternates STRING/DICTIONARY32 output on reused readers. Verification runs are
not throughput measurements. `DICT_OUTPUT=0` selects the STRING control.
`Q1_BUILD_DIR` selects another benchmark build directory; `CUDF_LIBRARY_DIR`
optionally prepends a libcudf directory to `LD_LIBRARY_PATH`.

For pinned-host input including transfers:

```sh
INPUT_MODE=pinned cpp/benchmarks/io/tpch_q1/run.sh Q1_INPUT_DIR > pinned.jsonl
```

All input remains pinned across scans in that mode. Initial disk reads/pinning
are setup, outside the scan timer. The GPU-resident mode also excludes initial
upload. Every timed Q1 scan includes decode, partial aggregation, final merge,
result download and final scaling/averages. Metadata transfers remain in the
GPU-resident timer. JSON reports payload H2D and storage-read counters explicitly.

## Validation

On upstream base `01d177cc42`, the reader fix passed all 141 hybrid-scan tests
and 644 full Parquet tests on 2026-12-11, including the chunked-reader suite and
15 dictionary-reader tests. One existing test is skipped and five are disabled.
Coverage includes option reuse, UTF-8 and binary values, empty results, mixed payloads,
row-group dictionary merging, page-pruned chunks, and separate output/temporary resources.
Pylibcudf tests remain for CI because the local environment lacks pylibcudf and PyArrow.
The shared filtering helper keeps intermediate strings on the temporary resource and releases decoded input and gather maps before dictionary encoding.

The Q1 checks and timings below were measured before the rebase to `01d177cc42`;
the harness has not been rerun on that base. Rebuilt libcudf and this packaged
harness against base `3add2722d9` on 2026-12-10 (Release, CUDA 13.0.88 compiler
targeting SM120, CUDA/NVRTC 13.2 at runtime).
Q1 matched independent references for boundary-case inputs and for newly re-encoded
fixtures read from pinned host memory, with decoded-value verification and
dictionary-option toggling enabled.
On reader fix `6717d37559`, after the filter/payload extension and independent review
fixes, a full GPU-resident SF1000 scan also passed the reference check, with exact group keys/counts and a
maximum relative numeric error of 6.88e-11.

The following six-scan measurement predates the filter/payload extension; this
benchmark uses the all-columns path. All six full GPU-resident SF1000 scans passed
the independent reference check:
exact group keys/counts, maximum relative numeric error **6.88e-11**. Median
throughput was **50.501 encoded GB/s** (**0.853156 seconds** for 43,084,134,146
encoded bytes), including Q1 and excluding initial upload. Individual scans
ranged from 49.630 to 51.456 GB/s. See
[`results/current-main-dictionary.jsonl`](results/current-main-dictionary.jsonl).
This is one six-scan process, not a PCIe-inclusive throughput measurement.

## Historical results

The JSON files under `results/` were measured on the preceding base
`dc00a67e6d5d89e55902e214abcc4a7fde3ad68d`, with the same adapted reduction PR and
dictionary-option fix. They are historical results, not measurements of this
newly synchronized base or of the portable build packaging.

| Reader output | Median encoded GB/s, GPU-resident |
|---|---:|
| STRING | 33.149 |
| DICTIONARY32, first process | 49.791 |
| DICTIONARY32, second process | 49.952 |

Each process ran six full scans of 43,084,134,146 selected encoded column-chunk
bytes and 5,999,989,709 rows across 60 files / 180 batches. Q1 group keys and counts
matched the independent DuckDB reference exactly; maximum relative numeric error
was 6.88e-11 under the checker's 1e-9 relative / 1e-7 absolute tolerance. These rates
exclude initial H2D and do not establish 50 GB/s PCIe-inclusive throughput.
