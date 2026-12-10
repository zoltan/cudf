/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// File/pinned input -> overlapped H2D, or an already GPU-resident Parquet file -> table batches.
// Pinned/device setup is measured separately; file-mode reads are inside the timer.
#include "q1.hpp"
#include "q1_pipeline.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/version_config.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime_api.h>
#include <nvtx3/nvtx3.hpp>

#include <cuda_profiler_api.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hs = cudf::io::parquet::experimental;
using Clock  = std::chrono::steady_clock;
void check(cudaError_t e)
{
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
double elapsed(Clock::time_point t)
{
  return std::chrono::duration<double>(Clock::now() - t).count();
}
struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream()
  {
    if (value) cudaStreamDestroy(value);
  }
  operator cuda::stream_ref() const { return cuda::stream_ref{value}; }
};
struct InputFile {
  std::string path;
  std::unique_ptr<hs::hybrid_scan_metadata> metadata;
  uint8_t* pinned{};
  uint8_t* device{};
  uint64_t bytes{};
  int fd{-1};
  ~InputFile()
  {
    if (device) cudaFree(device);
    if (pinned) cudaFreeHost(pinned);
    if (fd >= 0) close(fd);
  }
};
struct Batch {
  size_t file;
  uint64_t offset{}, bytes{}, rows{};
  std::vector<cudf::size_type> groups;
  std::vector<size_t> sizes;
  std::vector<uint64_t> source_offsets;
  struct Range {
    uint64_t offset, bytes, destination;
  };
  std::vector<Range> ranges;
};
struct Slot {
  uint8_t* data{};
  cudaEvent_t copied{};
  cudaEvent_t consumed{};
  bool copy_recorded{false}, consume_recorded{false};
  uint8_t* pinned{};
  std::future<void> input_ready;
  size_t task{std::numeric_limits<size_t>::max()};
  explicit Slot(size_t bytes, bool file_input, bool device_input = false)
  {
    if (device_input) return;
    check(cudaMalloc(reinterpret_cast<void**>(&data), bytes + 32));
    check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
    if (file_input) check(cudaMallocHost(reinterpret_cast<void**>(&pinned), bytes));
  }
  ~Slot()
  {
    if (input_ready.valid()) input_ready.wait();
    if (copied) {
      cudaEventSynchronize(copied);
      cudaEventDestroy(copied);
    }
    if (consumed) {
      cudaEventSynchronize(consumed);
      cudaEventDestroy(consumed);
    }
    if (data) cudaFree(data);
    if (pinned) cudaFreeHost(pinned);
  }
};

uint64_t storage_read_bytes()
{
  std::ifstream input("/proc/self/io");
  std::string key;
  uint64_t value;
  while (input >> key >> value)
    if (key == "read_bytes:") return value;
  throw std::runtime_error("cannot read process I/O counters");
}

void read_exact(int fd, uint8_t* ptr, size_t bytes, uint64_t offset)
{
  while (bytes) {
    auto n = pread(fd, ptr, bytes, offset);
    if (n <= 0) throw std::runtime_error("short Parquet read");
    ptr += n;
    bytes -= n;
    offset += n;
  }
}

int main(int argc, char** argv)
try {
  if (argc < 2)
    throw std::runtime_error(
      "usage: pipeline DATA_DIRECTORY_OR_FILE [RG_BATCH=32] [LANES=4] [PASSES=4] [MAX_FILES=0] "
      "[DICT=0] [VERIFY=0] [INPUT=pinned|file|device] "
      "[COMPUTE=copy|none|cudf|cudf_gpu|cudf_pipeline|sweep|compare] [SCANS_PER_PASS=1]");
  int group_size         = argc > 2 ? std::stoi(argv[2]) : 32;
  int lanes              = argc > 3 ? std::stoi(argv[3]) : 4;
  int passes             = argc > 4 ? std::stoi(argv[4]) : 4;
  int max_files          = argc > 5 ? std::stoi(argv[5]) : 0;
  bool dict              = argc > 6 && std::stoi(argv[6]);
  int verify_mode        = argc > 7 ? std::stoi(argv[7]) : 0;
  bool verify            = verify_mode != 0;
  std::string input_mode = argc > 8 ? argv[8] : "pinned";
  if (input_mode != "pinned" && input_mode != "file" && input_mode != "device")
    throw std::runtime_error("unknown input mode");
  bool file_input     = input_mode == "file";
  bool device_input   = input_mode == "device";
  std::string compute = argc > 9 ? argv[9] : "none";
  int scans_per_pass  = argc > 10 ? std::stoi(argv[10]) : 1;
  bool compare_lto    = compute == "compare";
  if (compare_lto && std::getenv("Q1_LTO"))
    throw std::runtime_error("compare sets LTO per pass; unset Q1_LTO");
  bool sweep             = compute == "sweep";
  bool pipelined         = compute == "cudf_pipeline" || sweep || compare_lto;
  bool gpu_partials_mode = pipelined || compute == "cudf_gpu";
  if (compute != "copy" && compute != "none" && compute != "cudf" && !gpu_partials_mode)
    throw std::runtime_error("unknown compute mode");
  if ((compare_lto || sweep || compute == "copy") && input_mode != "pinned")
    throw std::runtime_error("copy/sweep requires retained pinned host input");
  auto mode_for_pass = [&](int pass) -> std::string {
    if (compare_lto) return std::string{pass % 2 ? "lto_pipeline" : "cudf_pipeline"};
    if (sweep) return std::array<std::string, 3>{"copy", "none", "cudf_pipeline"}[pass % 3];
    return compute;
  };
  size_t copy_chunk_bytes =
    std::getenv("PROBE_COPY_CHUNK_BYTES") ? std::stoull(std::getenv("PROBE_COPY_CHUNK_BYTES")) : 0;
  bool copy_overlap         = std::getenv("PROBE_COPY_OVERLAP") != nullptr;
  bool normalize_scaled     = std::getenv("Q1_NORMALIZE_SCALED") != nullptr;
  auto const* verify_source = std::getenv("Q1_VERIFY_SOURCE");
  if (std::getenv("Q1_LTO") && !gpu_partials_mode)
    throw std::runtime_error("Q1_LTO requires a GPU partials compute mode");
  std::string compact_mode;
  if (std::getenv("Q1_COMPACT"))
    throw std::runtime_error("custom compact kernels excluded from this build");

  bool native_scaled = std::getenv("Q1_NATIVE_SCALED") != nullptr;
  if (native_scaled &&
      (normalize_scaled || (!gpu_partials_mode && compute != "none" && compute != "copy")))
    throw std::runtime_error(
      "native scaled Q1 requires GPU partials and no full-column normalization");
  if (group_size < 1 || lanes < 1 || passes < 1 || scans_per_pass < 1)
    throw std::runtime_error("positive arguments required");
  std::vector<std::string> paths;
  if (std::filesystem::is_regular_file(argv[1]))
    paths.push_back(argv[1]);
  else
    for (auto const& entry : std::filesystem::directory_iterator(argv[1]))
      if (entry.path().extension() == ".parquet") paths.push_back(entry.path());
  std::sort(paths.begin(), paths.end());
  if (max_files > 0 && paths.size() > size_t(max_files)) paths.resize(max_files);
  if (paths.empty()) throw std::runtime_error("no Parquet files");
  std::optional<size_t> initial_pool_bytes;
  if (auto* value = std::getenv("PROBE_POOL_BYTES")) initial_pool_bytes = std::stoull(value);
  auto mr      = rmm::mr::cuda_async_memory_resource{initial_pool_bytes};
  auto old_mr  = rmm::mr::set_current_device_resource(mr);
  auto options = cudf::io::parquet_reader_options::builder()
                   .column_names({"l_quantity",
                                  "l_extendedprice",
                                  "l_discount",
                                  "l_tax",
                                  "l_returnflag",
                                  "l_linestatus",
                                  "l_shipdate"})
                   .output_dict_columns(dict)
                   .build();
  std::vector<std::unique_ptr<InputFile>> files;
  std::vector<Batch> batches;
  uint64_t encoded_bytes = 0, expected_rows = 0;
  uint64_t device_resident_bytes = 0;
  double device_upload_seconds   = 0;
  size_t max_batch_bytes         = 0;
  auto staging_start             = Clock::now();
  for (auto const& path : paths) {
    auto file  = std::make_unique<InputFile>();
    file->path = path;
    int fd     = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path);
    file->fd  = fd;
    auto size = std::filesystem::file_size(path);
    uint32_t footer_size;
    read_exact(fd, reinterpret_cast<uint8_t*>(&footer_size), 4, size - 8);
    std::vector<uint8_t> footer(footer_size);
    read_exact(fd, footer.data(), footer.size(), size - 8 - footer_size);
    file->metadata =
      std::make_unique<hs::hybrid_scan_metadata>(std::span<uint8_t const>{footer}, options);
    hs::hybrid_scan_reader planner(*file->metadata);
    auto all_groups = planner.all_row_groups(options);
    struct Read {
      uint64_t offset, bytes, destination;
    };
    std::vector<Read> reads;
    for (size_t first = 0; first < all_groups.size(); first += group_size) {
      Batch batch;
      batch.file   = files.size();
      batch.offset = file->bytes;
      batch.groups.assign(all_groups.begin() + first,
                          all_groups.begin() + std::min(first + group_size, all_groups.size()));
      batch.rows  = planner.total_rows_in_row_groups(batch.groups);
      auto ranges = planner.all_column_chunks_byte_ranges(batch.groups, options);
      for (auto const& range : ranges) {
        uint64_t bytes = range.size(), offset = range.offset(), destination = file->bytes;
        batch.sizes.push_back(bytes);
        batch.source_offsets.push_back(offset);
        if (!batch.ranges.empty() &&
            batch.ranges.back().offset + batch.ranges.back().bytes == offset)
          batch.ranges.back().bytes += bytes;
        else
          batch.ranges.push_back({offset, bytes, batch.bytes});
        if (!reads.empty() && reads.back().offset + reads.back().bytes == offset &&
            reads.back().destination + reads.back().bytes == destination)
          reads.back().bytes += bytes;
        else
          reads.push_back({offset, bytes, destination});
        file->bytes += bytes;
        batch.bytes += bytes;
      }
      max_batch_bytes = std::max(max_batch_bytes, size_t(batch.bytes));
      expected_rows += batch.rows;
      batches.push_back(std::move(batch));
    }
    if (device_input) {
      // Keep the original complete file layout. No payload copies occur during a scan.
      check(cudaMallocHost(reinterpret_cast<void**>(&file->pinned), size));
      read_exact(fd, file->pinned, size, 0);
      check(cudaMalloc(reinterpret_cast<void**>(&file->device), size + 32));
      auto upload_start = Clock::now();
      check(cudaMemcpy(file->device, file->pinned, size, cudaMemcpyDefault));
      check(cudaMemset(file->device + size, 0, 32));
      check(cudaDeviceSynchronize());
      device_upload_seconds += elapsed(upload_start);
      device_resident_bytes += size;
      check(cudaFreeHost(file->pinned));
      file->pinned = nullptr;
      close(fd);
      file->fd = -1;
    } else if (!file_input) {
      check(cudaMallocHost(reinterpret_cast<void**>(&file->pinned), file->bytes));
      for (auto const& read : reads)
        read_exact(fd, file->pinned + read.destination, read.bytes, read.offset);
      close(fd);
      file->fd = -1;
    }
    encoded_bytes += file->bytes;
    files.push_back(std::move(file));
  }
  if (scans_per_pass > 1) {
    auto const original = batches;
    for (int scan = 1; scan < scans_per_pass; ++scan)
      batches.insert(batches.end(), original.begin(), original.end());
    encoded_bytes *= scans_per_pass;
    expected_rows *= scans_per_pass;
  }
  auto stage_seconds = elapsed(staging_start);
  std::cout << std::setprecision(10);
  std::cout
    << "{\"event\":\"config\",\"cudf\":\"" << CUDF_VERSION_MAJOR << "." << CUDF_VERSION_MINOR << "."
    << CUDF_VERSION_PATCH << "\",\"files\":" << files.size()
    << ",\"encoded_bytes\":" << encoded_bytes << ",\"rows\":" << expected_rows
    << ",\"batches\":" << batches.size() << ",\"group_size\":" << group_size
    << ",\"lanes\":" << lanes << ",\"dictionary_output\":" << dict
    << ",\"gpu_partials\":" << gpu_partials_mode << ",\"separate_aggregation_stream\":" << pipelined
    << ",\"decoded_buffers_per_lane\":" << (pipelined ? 2 : 1)
    << ",\"normalize_scaled\":" << normalize_scaled
    << ",\"initial_pool_bytes\":" << initial_pool_bytes.value_or(0)
    << ",\"lto_q1\":" << (std::getenv("Q1_LTO") != nullptr) << ",\"compact_q1\":\"" << compact_mode
    << "\""
    << ",\"native_scaled_q1\":" << native_scaled << ",\"nz_map\":\""
    << (std::getenv("LIBCUDF_PARQUET_NZ_MAP") ? std::getenv("LIBCUDF_PARQUET_NZ_MAP") : "unset")
    << "\""
    << ",\"compute\":\"" << compute << "\",\"shipdate_cutoff\":\"1998-09-02\""
    << ",\"max_batch_encoded_bytes\":" << max_batch_bytes
    << ",\"input_slots\":" << (device_input ? 0 : lanes * 2) << ",\"encoded_device_buffer_bytes\":"
    << (device_input ? device_resident_bytes : lanes * 2 * (max_batch_bytes + 32))
    << ",\"pinned_host_buffer_bytes\":"
    << (device_input ? 0
        : file_input ? lanes * 2 * max_batch_bytes
                     : encoded_bytes / scans_per_pass)
    << ",\"payload_h2d_in_timer\":" << !device_input << ",\"file_reads_in_timer\":" << file_input
    << ",\"host_input_pinned_for_all_passes\":" << (!device_input && !file_input)
    << ",\"compare_lto_q1\":" << compare_lto << ",\"sweep_copy_decode_q1\":" << sweep
    << ",\"scans_per_pass\":" << scans_per_pass
    << ",\"device_resident_bytes\":" << device_resident_bytes
    << ",\"device_upload_seconds\":" << device_upload_seconds
    << ",\"payload_h2d_bytes_per_pass\":" << (device_input ? 0 : encoded_bytes)
    << ",\"copy_chunk_bytes\":" << copy_chunk_bytes << ",\"copy_overlap_hint\":" << copy_overlap
    << ",\"kernel_pinned_copy_threshold\":" << cudf::get_kernel_pinned_copy_threshold()
    << ",\"allocate_host_as_pinned_threshold\":" << cudf::get_allocate_host_as_pinned_threshold()
    << ",\"verify_values\":" << verify << ",\"toggle_dictionary_option\":" << (verify_mode == 2)
    << ",\"input_mode\":\"" << input_mode << "\",\"setup_seconds\":" << stage_seconds
    << ",\"pinned_input_staging_seconds\":" << (file_input || device_input ? 0 : stage_seconds)
    << "}" << std::endl;

  std::atomic<size_t> next{0};
  std::atomic<uint64_t> rows{0}, emitted{0};
  std::atomic<uint64_t> transferred_bytes{0};
  std::atomic<int64_t> first_ns{std::numeric_limits<int64_t>::max()};
  std::atomic<bool> failed{false};
  std::vector<std::exception_ptr> errors(lanes);
  std::vector<q1::Partial> partials(lanes);
  std::vector<std::vector<std::unique_ptr<cudf::table>>> device_partials(lanes);
  Stream final_merge;
  std::barrier gate(lanes + 1);
  std::vector<std::thread> workers;
  Clock::time_point start;
  for (int lane = 0; lane < lanes; ++lane)
    workers.emplace_back([&, lane] {
      // Streams outlive the reader and its scratch, and both input slots.
      Stream transfer, decode;
      std::unique_ptr<q1::BatchPipeline> aggregation_pipeline;
      std::unique_ptr<Slot> slots[2];
      std::unique_ptr<hs::hybrid_scan_reader> reader;
      size_t reader_file = std::numeric_limits<size_t>::max();
      auto copy_input    = [&](void* destination, void const* source, size_t bytes) {
        if (copy_overlap) {
          cudaMemcpyAttributes attributes{};
          attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
          attributes.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
          size_t index              = 0;
          check(cudaMemcpyBatchAsync(
            &destination, &source, &bytes, 1, &attributes, &index, 1, transfer.value));
        } else {
          check(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDefault, transfer.value));
        }
      };
      auto stage = [&](Slot& slot, size_t task) {
        slot.task = task;
        if (task >= batches.size()) return;
        if (device_input) return;
        auto enqueue = [&, task] {
          auto const& batch = batches[task];
          uint8_t* source;
          if (file_input) {
            // Host staging may be overwritten only after its prior DMA completes.
            if (slot.copy_recorded) check(cudaEventSynchronize(slot.copied));
            nvtx3::scoped_range range{"pipeline.pread"};
            for (auto const& range : batch.ranges)
              read_exact(
                files[batch.file]->fd, slot.pinned + range.destination, range.bytes, range.offset);
            source = slot.pinned;
          } else
            source = files[batch.file]->pinned + batch.offset;
          // The decoded table owns its data; aggregation no longer borrows this
          // encoded slot. Reuse waits for the reader's last access on decode.
          if (slot.consume_recorded) check(cudaStreamWaitEvent(transfer.value, slot.consumed, 0));
          nvtx3::scoped_range range{"pipeline.h2d"};
          if (copy_chunk_bytes) {
            // Bound the bulk-copy queue so reader metadata transfers can make progress.
            for (size_t offset = 0; offset < batch.bytes; offset += copy_chunk_bytes) {
              auto bytes = std::min(copy_chunk_bytes, size_t(batch.bytes - offset));
              copy_input(slot.data + offset, source + offset, bytes);
              check(cudaStreamSynchronize(transfer.value));
            }
          } else {
            copy_input(slot.data, source, batch.bytes);
          }
          check(cudaMemsetAsync(slot.data + batch.bytes, 0, 32, transfer.value));
          check(cudaEventRecord(slot.copied, transfer.value));
          slot.copy_recorded = true;
          transferred_bytes.fetch_add(batch.bytes, std::memory_order_relaxed);
        };
        if (file_input || copy_chunk_bytes)
          slot.input_ready = std::async(std::launch::async, enqueue);
        else
          enqueue();
      };
      auto read = [&](Slot& slot) {
        auto const& batch = batches[slot.task];
        if (slot.input_ready.valid()) {
          nvtx3::scoped_range range{"pipeline.wait_input"};
          slot.input_ready.get();
        }
        if (!device_input) check(cudaStreamWaitEvent(decode.value, slot.copied, 0));
        if (reader_file != batch.file) {
          reader      = std::make_unique<hs::hybrid_scan_reader>(*files[batch.file]->metadata);
          reader_file = batch.file;
        }
        std::vector<cudf::device_span<uint8_t const>> spans;
        size_t offset = 0;
        for (size_t i = 0; i < batch.sizes.size(); ++i) {
          auto* source =
            device_input ? files[batch.file]->device + batch.source_offsets[i] : slot.data + offset;
          spans.emplace_back(source, batch.sizes[i]);
          offset += batch.sizes[i];
        }
        auto batch_options = options;
        // Validation mode 2 exercises changing the option on a reused reader.
        bool batch_dict = verify_mode == 2 ? slot.task % 2 == 0 : dict;
        batch_options.enable_output_dict_columns(batch_dict);
        auto table = [&] {
          nvtx3::scoped_range range{"pipeline.materialize"};
          return reader->materialize_all_columns(
            batch.groups, spans, batch_options, decode, cudf::get_current_device_resource_ref());
        }();
        if (!device_input) {
          check(cudaEventRecord(slot.consumed, decode.value));
          slot.consume_recorded = true;
        }
        if (normalize_scaled) {
          nvtx3::scoped_range range{"pipeline.normalize"};
          auto columns = table.tbl->release();
          auto type    = cudf::data_type{cudf::type_id::FLOAT64};
          auto divisor = cudf::numeric_scalar<double>{100.0, true, decode};
          for (int c = 0; c < 4; ++c) {
            if (columns[c]->type().id() != cudf::type_id::INT32)
              throw std::runtime_error("scaled Q1 normalization requires INT32 numeric columns");
            columns[c] =
              c == 0 ? cudf::cast(columns[c]->view(), type, decode)
                     : cudf::binary_operation(
                         columns[c]->view(), divisor, cudf::binary_operator::DIV, type, decode);
          }
          table.tbl = std::make_unique<cudf::table>(std::move(columns));
        }
        {
          nvtx3::scoped_range range{"pipeline.delivery_sync"};
          check(cudaStreamSynchronize(decode.value));
        }
        nvtx3::mark("pipeline.batch_ready");
        if (table.tbl->num_columns() != 7 || uint64_t(table.tbl->num_rows()) != batch.rows)
          throw std::runtime_error("batch output shape mismatch");
        for (int c : {4, 5}) {
          auto expected = batch_dict ? cudf::type_id::DICTIONARY32 : cudf::type_id::STRING;
          if (table.tbl->view().column(c).type().id() != expected)
            throw std::runtime_error("string output type does not honor output_dict_columns");
        }
        if (verify) {
          auto reference_options = options;
          reference_options.set_source(cudf::io::source_info(
            verify_source ? std::string{verify_source} : files[batch.file]->path));
          reference_options.set_row_groups({batch.groups});
          reference_options.enable_output_dict_columns(false);
          auto reference = cudf::io::read_parquet(reference_options, decode);
          for (int c = 0; c < 7; ++c) {
            auto actual = table.tbl->view().column(c);
            std::unique_ptr<cudf::column> decoded;
            if (actual.type().id() == cudf::type_id::DICTIONARY32) {
              decoded = cudf::dictionary::decode(cudf::dictionary_column_view{actual}, decode);
              actual  = decoded->view();
            }
            auto equal = cudf::binary_operation(actual,
                                                reference.tbl->view().column(c),
                                                cudf::binary_operator::NULL_EQUALS,
                                                cudf::data_type{cudf::type_id::BOOL8},
                                                decode);
            auto all   = cudf::reduce(equal->view(),
                                    *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                                    cudf::data_type{cudf::type_id::BOOL8},
                                    decode);
            if (!static_cast<cudf::numeric_scalar<bool>*>(all.get())->value(decode))
              throw std::runtime_error("decoded values differ from read_parquet");
          }
        }
        return table;
      };
      try {
        if (pipelined) aggregation_pipeline = std::make_unique<q1::BatchPipeline>(decode.value);
        slots[0] = std::make_unique<Slot>(max_batch_bytes, file_input, device_input);
        slots[1] = std::make_unique<Slot>(max_batch_bytes, file_input, device_input);
        stage(*slots[0], 0);
        auto warmup = read(*slots[0]);
        if (compute == "cudf") q1::cudf_batch(warmup.tbl->view(), decode.value);
        if (compare_lto) {
          auto lto = q1::lto_batch_device(warmup.tbl->view(), decode.value);
          std::vector<cudf::table_view> views{lto->view()};
          q1::lto_merge_device(views, decode.value);
        }
        if (gpu_partials_mode) {
          std::vector<std::unique_ptr<cudf::table>> warm_partials;
          if (pipelined) {
            auto index = aggregation_pipeline->acquire();
            aggregation_pipeline->submit(index, std::move(warmup.tbl));
            warm_partials = aggregation_pipeline->finish();
          } else {
            auto partial = q1::cudf_batch_device(warmup.tbl->view(), decode.value);
            if (partial) warm_partials.push_back(std::move(partial));
          }
          std::vector<cudf::table_view> views;
          for (auto const& partial : warm_partials)
            views.push_back(partial->view());
          q1::cudf_merge_device(views, decode.value);
        }
      } catch (...) {
        errors[lane] = std::current_exception();
        failed       = true;
      }
      gate.arrive_and_wait();
      for (int pass = 0; pass < passes; ++pass) {
        gate.arrive_and_wait();
        auto mode              = mode_for_pass(pass);
        bool pass_pipelined    = (mode == "cudf_pipeline" || mode == "lto_pipeline");
        bool pass_gpu_partials = pass_pipelined || mode == "cudf_gpu";
        try {
          if (!failed) {
            partials[lane] = {};
            stage(*slots[0], next.fetch_add(1));
            stage(*slots[1], next.fetch_add(1));
            size_t current = 0;
            while (!failed && slots[current]->task < batches.size()) {
              size_t output_slot = pass_pipelined ? aggregation_pipeline->acquire() : 0;
              cudf::io::table_with_metadata table;
              if (mode == "copy") {
                // A physical-transfer control: wait for DMA completion and count
                // source rows without claiming to have decoded them. The same
                // pinned allocation and two encoded slots serve all sweep modes.
                if (slots[current]->input_ready.valid()) slots[current]->input_ready.get();
                check(cudaEventSynchronize(slots[current]->copied));
                rows.fetch_add(batches[slots[current]->task].rows, std::memory_order_relaxed);
              } else {
                table = read(*slots[current]);
                rows.fetch_add(table.tbl->num_rows(), std::memory_order_relaxed);
              }
              emitted.fetch_add(1, std::memory_order_relaxed);
              auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
              auto previous = first_ns.load();
              while (ns < previous && !first_ns.compare_exchange_weak(previous, ns)) {}
              // The pipelined path transfers table ownership to an event-protected slot.
              // Other modes consume on the allocation stream. first_batch_ms measures
              // decoded-table readiness; the pass timer waits for the complete Q1 result.
              if (pass_pipelined)
                aggregation_pipeline->submit(output_slot, std::move(table.tbl));
              else if (pass_gpu_partials) {
                nvtx3::scoped_range range{"pipeline.aggregate"};
                auto partial = q1::cudf_batch_device(table.tbl->view(), decode.value);
                if (partial) device_partials[lane].push_back(std::move(partial));
              } else if (mode == "cudf") {
                nvtx3::scoped_range range{"pipeline.aggregate"};
                q1::merge(partials[lane], q1::cudf_batch(table.tbl->view(), decode.value));
              }
              stage(*slots[current], next.fetch_add(1));
              current ^= 1;
            }
            if (pass_pipelined) device_partials[lane] = aggregation_pipeline->finish();
          }
        } catch (...) {
          errors[lane] = std::current_exception();
          failed       = true;
        }
        try {
          // Drain any host read/enqueue task even on errors, before the pass barrier.
          for (auto& slot : slots)
            if (slot && slot->input_ready.valid()) slot->input_ready.get();
          check(cudaStreamSynchronize(transfer.value));
          check(cudaStreamSynchronize(decode.value));
        } catch (...) {
          errors[lane] = std::current_exception();
          failed       = true;
        }
        gate.arrive_and_wait();
        // Keep allocation streams alive until main has merged and released GPU partials.
        gate.arrive_and_wait();
      }
    });
  gate.arrive_and_wait();
  for (int pass = 0; pass < passes; ++pass) {
    auto mode = mode_for_pass(pass);
    if (compare_lto) q1::set_lto_enabled(mode == "lto_pipeline");
    bool pass_gpu_partials =
      mode == "cudf_gpu" || (mode == "cudf_pipeline" || mode == "lto_pipeline");
    bool has_q1       = mode != "copy" && mode != "none";
    next              = 0;
    rows              = 0;
    emitted           = 0;
    transferred_bytes = 0;
    first_ns          = std::numeric_limits<int64_t>::max();
    if (std::getenv("PROBE_PROFILE") && pass == (passes > 1 ? 1 : 0)) check(cudaProfilerStart());
    auto storage_before = storage_read_bytes();
    start               = Clock::now();
    gate.arrive_and_wait();
    gate.arrive_and_wait();
    q1::Partial combined{};
    std::vector<q1::Row> result;
    if (!failed && has_q1) {
      try {
        if (pass_gpu_partials) {
          nvtx3::scoped_range range{"pipeline.final_merge"};
          std::vector<cudf::table_view> views;
          for (auto const& lane_partials : device_partials)
            for (auto const& partial : lane_partials)
              views.push_back(partial->view());
          combined = q1::cudf_merge_device(views, final_merge.value);
        } else
          for (auto const& partial : partials)
            q1::merge(combined, partial);
        result = q1::finalize(combined);
      } catch (...) {
        errors[0] = std::current_exception();
        failed    = true;
      }
    }
    if (pass_gpu_partials) {
      check(cudaStreamSynchronize(final_merge.value));
      for (auto& lane_partials : device_partials)
        lane_partials.clear();
    }
    // Includes computation completion, result transfer, lane merge, averages and ordering.
    auto seconds       = elapsed(start);
    auto storage_bytes = storage_read_bytes() - storage_before;
    if (!failed && (rows != expected_rows || emitted != batches.size())) {
      errors[0] = std::make_exception_ptr(std::runtime_error("missing batch/rows"));
      failed    = true;
    }
    if (!failed && transferred_bytes != (device_input ? 0 : encoded_bytes)) {
      errors[0] = std::make_exception_ptr(std::runtime_error("payload H2D byte count mismatch"));
      failed    = true;
    }
    uint64_t pool_reserved = 0, pool_used = 0;
    check(
      cudaMemPoolGetAttribute(mr.pool_handle(), cudaMemPoolAttrReservedMemCurrent, &pool_reserved));
    check(cudaMemPoolGetAttribute(mr.pool_handle(), cudaMemPoolAttrUsedMemCurrent, &pool_used));
    std::cout << "{\"event\":\"pass\",\"pass\":" << pass << ",\"seconds\":" << seconds
              << ",\"compute\":\"" << mode << "\""
              << ",\"rows_are_decoded\":" << (mode != "copy") << ",\"first_batch_event\":\""
              << (mode == "copy" ? "h2d_complete" : "decoded") << "\""
              << ",\"GBps\":" << (failed ? 0 : encoded_bytes / 1e9 / seconds)
              << ",\"rows\":" << rows << ",\"batches\":" << emitted
              << ",\"first_batch_ms\":" << first_ns / 1e6
              << ",\"storage_read_bytes\":" << storage_bytes
              << ",\"pool_reserved_bytes\":" << pool_reserved
              << ",\"pool_used_bytes\":" << pool_used
              << ",\"payload_h2d_bytes\":" << transferred_bytes << ",\"failed\":" << failed << "}"
              << std::endl;
    if (!failed && has_q1) q1::print_result(std::cout, pass, result);
    gate.arrive_and_wait();
  }
  if (std::getenv("PROBE_PROFILE")) check(cudaProfilerStop());
  for (auto& worker : workers)
    worker.join();
  for (auto const& error : errors)
    if (error) std::rethrow_exception(error);
  rmm::mr::set_current_device_resource(std::move(old_mr));
  return 0;
} catch (std::exception const& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
