/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "q1.hpp"

#include <nvtx3/nvtx3.hpp>

#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace q1 {
// Two decoded tables per lane; separate host threads allow cuDF's synchronous
// control steps on one stream to overlap GPU work submitted by the other thread.
class BatchPipeline {
  static void check(cudaError_t e)
  {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
  }
  struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming)); }
    ~Event()
    {
      if (value) cudaEventDestroy(value);
    }
  };
  struct Item {
    std::unique_ptr<cudf::table> table;
    Event ready, done;
    bool done_recorded{false};
  };

 public:
  explicit BatchPipeline(cudaStream_t decode) : decode_(decode)
  {
    check(cudaStreamCreateWithFlags(&aggregate_, cudaStreamNonBlocking));
    try {
      worker_ = std::thread([this] { run(); });
    } catch (...) {
      cudaStreamDestroy(aggregate_);
      throw;
    }
  }
  BatchPipeline(BatchPipeline const&)            = delete;
  BatchPipeline& operator=(BatchPipeline const&) = delete;
  ~BatchPipeline()
  {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    changed_.notify_all();
    worker_.join();
    cudaStreamSynchronize(aggregate_);
    cudaStreamSynchronize(decode_);
    for (auto& item : items_)
      item.table.reset();
    partials_.clear();
    cudaStreamSynchronize(aggregate_);
    cudaStreamDestroy(aggregate_);
  }
  // Called before decoding, so at most two owning decoded tables exist per lane.
  size_t acquire()
  {
    size_t index;
    {
      nvtx3::scoped_range range{"pipeline.wait_free_slot"};
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return error_ || !free_.empty(); });
      if (error_) std::rethrow_exception(error_);
      index = free_.front();
      free_.pop_front();
    }
    auto& item = items_[index];
    // Input columns belong to the decode stream. Retire them only after the
    // aggregation stream's last access completes; a CPU queue handoff is insufficient.
    if (item.done_recorded) {
      nvtx3::scoped_range range{"pipeline.retire_input"};
      check(cudaEventSynchronize(item.done.value));
    }
    item.table.reset();
    return index;
  }
  void submit(size_t index, std::unique_ptr<cudf::table> table)
  {
    items_[index].table = std::move(table);
    check(cudaEventRecord(items_[index].ready.value, decode_));
    {
      std::lock_guard lock(mutex_);
      pending_.push_back(index);
    }
    changed_.notify_all();
  }
  std::vector<std::unique_ptr<cudf::table>> finish()
  {
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return error_ || (pending_.empty() && !active_); });
      if (error_) std::rethrow_exception(error_);
    }
    check(cudaStreamSynchronize(aggregate_));
    for (auto& item : items_)
      item.table.reset();
    auto result = std::move(partials_);
    partials_.clear();
    return result;
  }

 private:
  void run() noexcept
  {
    try {
      while (true) {
        size_t index;
        {
          std::unique_lock lock(mutex_);
          changed_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
          if (pending_.empty()) return;
          index = pending_.front();
          pending_.pop_front();
          active_ = true;
        }
        auto& item = items_[index];
        check(cudaStreamWaitEvent(aggregate_, item.ready.value, 0));
        {
          nvtx3::scoped_range range{"pipeline.aggregate"};
          auto partial = cudf_batch_device(item.table->view(), aggregate_);
          if (partial) partials_.push_back(std::move(partial));
        }
        check(cudaEventRecord(item.done.value, aggregate_));
        item.done_recorded = true;
        {
          std::lock_guard lock(mutex_);
          free_.push_back(index);
          active_ = false;
        }
        changed_.notify_all();
      }
    } catch (...) {
      {
        std::lock_guard lock(mutex_);
        error_  = std::current_exception();
        active_ = false;
      }
      changed_.notify_all();
    }
  }
  cudaStream_t decode_, aggregate_{};
  std::array<Item, 2> items_;
  std::vector<std::unique_ptr<cudf::table>> partials_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<size_t> free_{0, 1}, pending_;
  bool active_{false}, stopping_{false};
  std::exception_ptr error_;
  std::thread worker_;
};
}  // namespace q1
