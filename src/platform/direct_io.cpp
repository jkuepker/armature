// src/platform/direct_io.cpp — Cross-platform macOS & Linux direct I/O and socket shims.

#include "platform/direct_io.hpp"

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace armature::platform {

void DirectFile::close() noexcept {
    if (fd < 0) return;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!used_direct) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
    ::close(fd);
    fd = -1;
    used_direct = false;
}

Status open_direct_read(const char* path, DirectFile* out, bool force_buffered) noexcept {
    if (!path || !out) {
        return Status::Err(ErrorCode::InvalidArgument, "open_direct_read: null arg");
    }
    out->close();
    if (force_buffered) {
        const int bfd = ::open(path, O_RDONLY);
        if (bfd < 0) return Status::Err(ErrorCode::IoError, "open_direct_read (buffered) failed");
        out->fd = bfd;
        out->used_direct = false;
        return Status::Ok();
    }

#if defined(__linux__) && defined(O_DIRECT)
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        out->fd = fd;
        out->used_direct = true;
        return Status::Ok();
    }
    if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
        fd = ::open(path, O_RDONLY);
        if (fd >= 0) {
            out->fd = fd;
            out->used_direct = false;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::IoError, "open_direct_read failed");
#else
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "open_direct_read failed");
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    out->fd = fd;
    out->used_direct = true;
    return Status::Ok();
#endif
}

Status open_direct_write_create(const char* path, DirectFile* out, bool force_buffered) noexcept {
    if (!path || !out) {
        return Status::Err(ErrorCode::InvalidArgument, "open_direct_write_create: null arg");
    }
    out->close();

    constexpr int base_flags = O_WRONLY | O_CREAT | O_TRUNC;
    if (force_buffered) {
        const int bfd = ::open(path, base_flags, 0644);
        if (bfd < 0) return Status::Err(ErrorCode::IoError, "open_direct_write_create (buffered) failed");
        out->fd = bfd;
        out->used_direct = false;
        return Status::Ok();
    }
#if defined(__linux__) && defined(O_DIRECT)
    int fd = ::open(path, base_flags | O_DIRECT, 0644);
    if (fd >= 0) {
        out->fd = fd;
        out->used_direct = true;
        return Status::Ok();
    }
    if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
        fd = ::open(path, base_flags, 0644);
        if (fd >= 0) {
            out->fd = fd;
            out->used_direct = false;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::IoError, "open_direct_write_create failed");
#else
    int fd = ::open(path, base_flags, 0644);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "open_direct_write_create failed");
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    out->fd = fd;
    out->used_direct = true;
    return Status::Ok();
#endif
}

Status pread_all(int fd, void* dst, uint64_t bytes, uint64_t offset) noexcept {
    auto* ptr = static_cast<uint8_t*>(dst);
    uint64_t remaining = bytes;
    uint64_t off = offset;
    while (remaining > 0) {
        ssize_t n = ::pread(fd, ptr, static_cast<size_t>(remaining), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, "pread failed");
        }
        if (n == 0) {
            return Status::Err(ErrorCode::IoError, "pread hit unexpected EOF");
        }
        ptr += n;
        off += static_cast<uint64_t>(n);
        remaining -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

Status pwrite_all(int fd, const void* src, uint64_t bytes, uint64_t offset) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(src);
    uint64_t remaining = bytes;
    uint64_t off = offset;
    while (remaining > 0) {
        ssize_t n = ::pwrite(fd, ptr, static_cast<size_t>(remaining), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, "pwrite failed");
        }
        ptr += n;
        off += static_cast<uint64_t>(n);
        remaining -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

Status file_size(int fd, uint64_t* out_bytes) noexcept {
    if (fd < 0 || !out_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "file_size: invalid arg");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        return Status::Err(ErrorCode::IoError, "fstat failed");
    }
    *out_bytes = static_cast<uint64_t>(st.st_size);
    return Status::Ok();
}

void* alloc_aligned(size_t alignment, size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, bytes) != 0) {
        return nullptr;
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
    std::free(ptr);
}

void configure_low_latency_socket(int fd, bool enable_keepalive) noexcept {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0 && (flags & O_NONBLOCK)) {
        ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (enable_keepalive) {
        (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    }
}

void arm_quick_ack(int fd) noexcept {
#ifdef TCP_QUICKACK
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#else
    (void)fd;
#endif
}

int send_nosigpipe_flags() noexcept {
#ifdef MSG_NOSIGNAL
    return MSG_NOSIGNAL;
#else
    return 0;
#endif
}

} // namespace armature::platform
