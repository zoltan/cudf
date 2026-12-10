# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write and verify the winning Q1 encoding for every SF1000 lineitem file."""

import argparse
import concurrent.futures
import json
import pathlib
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=pathlib.Path)
parser.add_argument("destination", type=pathlib.Path)
parser.add_argument("--workers", type=int, default=4)
args = parser.parse_args()
source = args.source
destination = args.destination
if source.resolve() == destination.resolve():
    raise ValueError("source and destination must differ")
destination.mkdir(parents=True, exist_ok=True)
inputs = sorted(source.glob("*.parquet"))
if not inputs:
    raise ValueError("no input Parquet files")
if any((destination / p.name).exists() for p in inputs):
    raise ValueError("destination already contains input filenames")
columns = [
    "l_quantity",
    "l_extendedprice",
    "l_discount",
    "l_tax",
    "l_returnflag",
    "l_linestatus",
    "l_shipdate",
]
pa.set_cpu_count(8)
started = time.perf_counter()


def convert(table):
    arrays = []
    for i, c in enumerate(columns):
        array = table.column(i).combine_chunks()
        if array.null_count:
            raise ValueError(f"{c}: null input is unsupported")
        if i < 4:
            if not pa.types.is_float64(array.type):
                raise ValueError(f"{c}: expected original FLOAT64 input")
            values = array.to_numpy()
            scale = 1 if i == 0 else 100
            wide = np.rint(values * scale).astype(np.int64)
            assert (
                wide.min() >= np.iinfo(np.int32).min
                and wide.max() <= np.iinfo(np.int32).max
            )
            ints = wide.astype(np.int32)
            assert np.array_equal(
                values.view(np.uint64),
                (ints.astype(np.float64) / scale).view(np.uint64),
            ), c
            array = pa.array(ints)
        arrays.append(array)
    schema = pa.schema(
        [
            pa.field(c, arrays[i].type, nullable=False)
            for i, c in enumerate(columns)
        ],
        metadata={b"q1_numeric_divisors": b"1,100,100,100"},
    )
    return pa.Table.from_arrays(arrays, schema=schema)


def rewrite(path):
    original = pq.ParquetFile(path)
    temporary = destination / (path.name + ".inprogress")
    output = destination / path.name
    first = convert(original.read_row_group(0, columns=columns))
    with pq.ParquetWriter(
        temporary,
        first.schema,
        version="2.6",
        data_page_version="2.0",
        use_dictionary=columns[4:6],
        compression="NONE",
        column_encoding={
            c: "DELTA_BINARY_PACKED" for c in columns[:4] + columns[6:]
        },
        max_rows_per_page=65536,
        data_page_size=1024 * 1024,
    ) as writer:
        for rg in range(original.num_row_groups):
            expected = (
                first
                if rg == 0
                else convert(original.read_row_group(rg, columns=columns))
            )
            writer.write_table(expected, row_group_size=expected.num_rows)
    actual = pq.ParquetFile(temporary)
    assert actual.num_row_groups == original.num_row_groups
    for rg in range(original.num_row_groups):
        expected = (
            first
            if rg == 0
            else convert(original.read_row_group(rg, columns=columns))
        )
        assert actual.read_row_group(rg).equals(expected), (path, rg)
    encoded = sum(
        actual.metadata.row_group(r).column(c).total_compressed_size
        for r in range(actual.num_row_groups)
        for c in range(len(columns))
    )
    temporary.replace(output)
    result = dict(
        file=path.name,
        rows=actual.metadata.num_rows,
        row_groups=actual.num_row_groups,
        encoded_bytes=encoded,
        all_values_verified=True,
        float64_roundtrip_bitwise_exact=True,
    )
    print(
        json.dumps(dict(**result, seconds=time.perf_counter() - started)),
        flush=True,
    )
    return result


with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    results = list(pool.map(rewrite, inputs))
manifest = dict(
    source=str(source),
    destination=str(destination),
    files=results,
    rows=sum(r["rows"] for r in results),
    encoded_bytes=sum(r["encoded_bytes"] for r in results),
    seconds=time.perf_counter() - started,
    pyarrow=pa.__version__,
)
(destination / "rewrite-manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
