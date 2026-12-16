/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/fsync/fsync_process.h"

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <format>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace isaac::os {
namespace {

// Only async-signal-safe calls are permitted in the child between fork and exec.
[[noreturn]] void report_child_error(int fd, int error) noexcept {
  ssize_t result;
  do {
    result = write(fd, &error, sizeof(error));
  } while (result < 0 && errno == EINTR);
  _exit(127);
}

[[noreturn]] void exec_frame_sync(char* const argv[], pid_t parent, int error_fd) noexcept {
  if (prctl(PR_SET_PDEATHSIG, SIGTERM) == -1) report_child_error(error_fd, errno);
  if (getppid() != parent) report_child_error(error_fd, ESRCH);
  // The application handles terminal interrupts. Keep triggers active until graph cleanup finishes.
  if (setpgid(0, 0) == -1) report_child_error(error_fd, errno);
  sigset_t unblocked;
  sigemptyset(&unblocked);
  if (sigprocmask(SIG_SETMASK, &unblocked, nullptr) == -1) report_child_error(error_fd, errno);
  execv(argv[0], argv);
  report_child_error(error_fd, errno);
}

// A successful exec closes the write end. A setup or exec failure sends its errno first.
int read_exec_result(int fd) noexcept {
  int error = 0;
  ssize_t count;
  do {
    count = read(fd, &error, sizeof(error));
  } while (count < 0 && errno == EINTR);
  if (count < 0) return errno;
  if (count == 0) return 0;
  return count == sizeof(error) ? error : EIO;
}

}  // namespace

void FsyncProcess::start() {
  if (pid_ > 0) {
    throw std::system_error(EALREADY, std::generic_category(),
                            "Camera frame sync has already been started");
  }
  if (command_.empty()) return;
  std::this_thread::sleep_for(delay_);
  std::vector<char*> arguments;
  for (std::string& argument : command_) arguments.push_back(argument.data());
  arguments.push_back(nullptr);
  char* const* argv = arguments.data();
  int status_pipe[2];
  if (pipe2(status_pipe, O_CLOEXEC) == -1) {
    throw std::system_error(errno, std::generic_category(), "Unable to start camera frame sync");
  }
  const pid_t parent = getpid();
  const pid_t child = fork();
  if (child == 0) {
    close(status_pipe[0]);
    exec_frame_sync(argv, parent, status_pipe[1]);
  }
  const int fork_error = errno;
  close(status_pipe[1]);
  if (child < 0) {
    close(status_pipe[0]);
    throw std::system_error(fork_error, std::generic_category(),
                            "Unable to start camera frame sync");
  }
  pid_ = child;
  const int error = read_exec_result(status_pipe[0]);
  close(status_pipe[0]);
  if (error != 0) {
    stop();
    throw std::system_error(error, std::generic_category(),
                            "Unable to execute " + command_.front());
  }
}

void FsyncProcess::check_running() {
  if (command_.empty()) return;
  if (pid_ <= 0) throw std::runtime_error("Camera frame sync is not running.");
  int status{};
  pid_t child;
  do {
    child = waitpid(pid_, &status, WNOHANG);
  } while (child < 0 && errno == EINTR);
  if (child == 0) return;
  if (child < 0) {
    const int error = errno;
    if (error == ECHILD) pid_ = -1;
    throw std::system_error(error, std::generic_category(), "Unable to check camera frame sync");
  }
  pid_ = -1;
  if (WIFEXITED(status)) {
    throw std::runtime_error(std::format(
        "Camera frame sync exited with status {}. Stopping the graph.", WEXITSTATUS(status)));
  }
  throw std::runtime_error(std::format(
      "Camera frame sync terminated by signal {}. Stopping the graph.", WTERMSIG(status)));
}

void FsyncProcess::stop() noexcept {
  if (pid_ <= 0) return;
  static_cast<void>(kill(pid_, SIGTERM));
  int status = 0;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const auto child = waitpid(pid_, &status, WNOHANG);
    if (child == pid_ || (child < 0 && errno == ECHILD)) {
      pid_ = -1;
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
  }
  static_cast<void>(kill(pid_, SIGKILL));
  while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
    // Reap the child even if a signal interrupted the wait.
  }
  pid_ = -1;
}

}  // namespace isaac::os
