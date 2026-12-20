#pragma once

// src/platform/direct_io.hpp — Cross-platform 16 KiB-aligned direct file I/O & low-latency socket shims.
// macOS: F_NOCACHE + F_RDAHEAD=0, SO_NOSIGPIPE.
// Linux: O_DIRECT + POSIX_FADV_DONTNEED fallback, MSG_NOSIGNAL, TCP_QUICKACK.

#include "armature/types.hpp"

#include <cstddef>
#include <cstdint>

namespace armature::platform {

struct DirectFile {
    int  fd          = -1;
    bool used_direct = false;

    DirectFile() noexcept = default;
    ~DirectFile() noexcept { close(); }

    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    DirectFile(DirectFile&& other) noexcept : fd(other.fd), used_direct(other.used_direct) {
        other.fd = -1;
        other.used_direct = false;
    }

    DirectFile& operator=(DirectFile&& other) noexcept {
        if (this != &other) {
            close();
            fd = other.fd;
            used_direct = other.used_direct;
            other.fd = -1;
            other.used_direct = false;
        }
        return *this;
    }

    void close() noexcept;
    bool valid() const noexcept { return fd >= 0; }
};

// `force_buffered == true` skips O_DIRECT / F_NOCACHE (plain buffered fd, `used_direct == false`);
// used by tests and by callers that already know the filesystem rejects direct I/O.
Status open_direct_read(const char* path, DirectFile* out, bool force_buffered = false) noexcept;
Status open_direct_write_create(const char* path, DirectFile* out, bool force_buffered = false) noexcept;

Status pread_all(int fd, void* dst, uint64_t bytes, uint64_t offset) noexcept;
Status pwrite_all(int fd, const void* src, uint64_t bytes, uint64_t offset) noexcept;
Status file_size(int fd, uint64_t* out_bytes) noexcept;

void* alloc_aligned(size_t alignment, size_t bytes) noexcept;
void  free_aligned(void* ptr) noexcept;

// Low-latency socket helpers (shared by armature_server).
void configure_low_latency_socket(int fd, bool enable_keepalive) noexcept;
void arm_quick_ack(int fd) noexcept;
int  send_nosigpipe_flags() noexcept;

} // namespace armature::platform
