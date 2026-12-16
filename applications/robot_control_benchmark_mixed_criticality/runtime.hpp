/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Provides shared host utilities for the controller and observer processes.
// Handles CPU affinity, real-time scheduling, memory locking, time measurement
// and result files. Snapshot and queue helpers exchange data between workloads;
// snapshot access keeps the previous complete value when a lock is unavailable.

#pragma once
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <fstream>
#include <mutex>
#include <system_error>

#include "wire.hpp"
namespace isaac::os::mixed_criticality {
inline volatile std::sig_atomic_t& stop_requested() {
  static volatile std::sig_atomic_t stopped = 0;
  return stopped;
}
inline void install_stop_handlers() {
  stop_requested() = 0;
  std::signal(SIGINT, [](int) { stop_requested() = 1; });
  std::signal(SIGTERM, [](int) { stop_requested() = 1; });
}
inline uint64_t mono_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
inline void place(int cpu, int priority = 0, const char* name = nullptr) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (const int error = pthread_setaffinity_np(pthread_self(), sizeof(set), &set))
    throw std::system_error(error, std::generic_category(),
                            "Unable to set affinity to CPU " + std::to_string(cpu));
  sched_param p{priority};
  if (const int error =
          pthread_setschedparam(pthread_self(), priority ? SCHED_FIFO : SCHED_OTHER, &p))
    throw std::system_error(error, std::generic_category(),
                            std::string("Unable to set ") +
                                (priority ? "SCHED_FIFO" : "SCHED_OTHER") + " priority " +
                                std::to_string(priority) + " on CPU " + std::to_string(cpu));
  if (name) pthread_setname_np(pthread_self(), name);
  const int actual_cpu = sched_getcpu();
  if (actual_cpu < 0)
    throw std::system_error(errno, std::generic_category(), "Unable to read the current CPU");
  if (actual_cpu != cpu)
    throw std::runtime_error("The thread is on CPU " + std::to_string(actual_cpu) +
                             ". Requested CPU " + std::to_string(cpu) + ".");
}
// Nonblocking latest snapshot: readers retain the previous complete snapshot on contention.
// A contended publisher counts/rejects this update rather than blocking the I/O thread.
template <class T>
class Latest {
  std::mutex mutex_;
  T value_{};
  bool valid_ = false;

 public:
  bool publish(const T& value) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    value_ = value;
    valid_ = true;
    return true;
  }
  bool read(T& value) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !valid_) return false;
    value = value_;
    return true;
  }
};
inline void lock_memory() {
  if (mlockall(MCL_CURRENT))
    throw std::system_error(errno, std::generic_category(),
                            "Unable to lock current memory mappings");
  char stack[65536];
  volatile char* pages = stack;
  for (size_t i = 0; i < sizeof(stack); i += 4096) pages[i] = 0;
  if (mlock(stack, sizeof(stack)))
    throw std::system_error(errno, std::generic_category(),
                            "Unable to lock the 64 KiB stack buffer");
}
inline void save_faults(std::ofstream& out, const rusage& a, const rusage& b) {
  out << "minor_faults=" << b.ru_minflt - a.ru_minflt
      << " major_faults=" << b.ru_majflt - a.ru_majflt << '\n';
}
inline std::ofstream artifact(const std::string& path) {
  std::ofstream f;
  f.exceptions(std::ios::failbit | std::ios::badbit);
  try {
    f.open(path);
  } catch (const std::ios_base::failure& error) {
    throw std::runtime_error("Unable to open benchmark artifact " + path + " (" + error.what() +
                             ").");
  }
  return f;
}
}  // namespace isaac::os::mixed_criticality
