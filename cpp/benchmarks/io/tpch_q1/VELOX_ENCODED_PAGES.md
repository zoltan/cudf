# Encoded-page consumer experiment for Velox Q1

This branch extends the existing Q1 benchmark branch with an experimental reader
interface used by `zoltan/velox`, branch `bench/tpch-q1-standard-scan`.

`hybrid_scan_multifile::prepare_encoded_pages` reuses reader preparation, page
discovery and decompression, then exposes borrowed page and dictionary views
before decoded-column allocation. Consumers must finish GPU work before the next
reader operation or reader destruction. The interface accepts whole row groups,
without a row filter, skip or row limit. Unsupported nullable, nested or V1 page
layouts return `nullopt`; callers can materialize the same batch normally.
Consumers must additionally validate their supported encodings, logical types,
column alignment and dictionary domain before updating aggregation state.

`next_table_chunk_row_count()` exposes the already computed input-row range for
the next all-columns chunk. It prepares but does not consume that chunk. This
lets connectors count consumed input independently of rows surviving AST filters.
It returns zero at EOF or for an empty chunk and excludes metadata-pruned input.

This is a default-off experimental consumer path, not a general aggregate API.
The Velox implementation reconstructs values in small register/shared-memory
tiles and emits GPU partial states. It does not aggregate directly over
unreconstructed deltas. Ordinary reader paths remain available for fallback.

Validation with the matching Velox implementation on 2026-12-12: 21 AST/scan,
64 TableScan and 3 split-reader tests passed; two multi-GPU tests were skipped.
Five focused tests passed both GPU memcheck and synccheck with zero errors.
Full SF1000 Q1 matched the independent reference. The chunk-count accessor was
covered by ordinary/aggregate scans, tiny chunks, partial rejection and full
rejection. The full cuDF test suite was not built for these additions.

The source in this commit matches the cuDF sources used for those runs. See the
Velox branch's `velox/experimental/cudf/benchmarks/q1_standard_scan` directory for
results, limits and reproduction instructions. This branch retains the existing
scalar LTO reduction port and dictionary-output fix from its Q1 benchmark base.
