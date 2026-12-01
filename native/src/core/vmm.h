// RTX 5080 port: one contiguous device virtual range whose leading part is backed by VRAM and whose tail by
// pinned host memory (CUDA virtual memory management, CU_MEM_LOCATION_TYPE_HOST). Kernels index it like any
// device array; reads of the host-backed tail cross PCIe (about 53 GB/s on a PCIe 5.0 x16 RTX 5080 under WSL2).
// Used for routed experts: hot experts first (VRAM), then cold ones (host), pruned ones not mapped at all.
//
// The driver functions are resolved at run time (cudaGetDriverEntryPointByVersion), so nothing links
// libcuda directly (the private toolkit has no stub library).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct CUstream_st;

namespace ingine {

using cudaStream_t_ptr = CUstream_st*;

class TieredBuffer {
 public:
  TieredBuffer() noexcept = default;
  // `bytes` of virtual range (rounded up to the 2 MiB granularity); the first `device_bytes` (rounded up,
  // at most the range) in VRAM, the rest in host memory. Throws on failure. Contents are undefined.
  TieredBuffer(std::size_t bytes, std::size_t device_bytes);
  ~TieredBuffer();
  TieredBuffer(const TieredBuffer&) = delete;
  TieredBuffer& operator=(const TieredBuffer&) = delete;
  TieredBuffer(TieredBuffer&& o) noexcept;
  TieredBuffer& operator=(TieredBuffer&& o) noexcept;

  void* data() const noexcept { return reinterpret_cast<void*>(va_); }
  std::size_t size() const noexcept { return size_; }
  std::size_t device_bytes() const noexcept { return dev_; }  // the leading VRAM part (fixed at construction)
  std::size_t host_bytes() const noexcept { return size_ - dev_; }

  // Bytes of the allocation granularity (2 MiB).
  static std::size_t granularity();

  // Movable tier (v3): the host tail is mapped in granularity-sized chunks, chunk i at offset
  // device_bytes() + i * granularity(); a chunk can be backed by a VRAM copy while memory is free (promote) and
  // returned to its host pages at any time (demote, no copy: the host pages keep the data). The address never
  // changes, so kernels and CUDA graphs are unaffected; the caller guarantees no kernel or copy touches the chunk
  // while it is remapped (synchronise first). Contents must not change after load (read-only weights).
  // v4: a chunk is chunk_bytes() (INGINE_TIER_CHUNK_MIB, default 8 MiB, a multiple of the granularity); the last
  // one may be shorter (chunk_size). Fewer, larger chunks: under WSL2 each driver call is a round trip to the host.
  std::size_t tail_chunks() const noexcept { return chunk_dev_.size(); }
  std::size_t chunk_bytes() const noexcept { return chunk_; }
  std::size_t chunk_size(std::size_t i) const noexcept {
    const std::size_t tail = size_ - dev_, off = i * chunk_;
    return off >= tail ? 0 : (tail - off < chunk_ ? tail - off : chunk_);
  }
  std::size_t promoted_bytes() const noexcept;
  bool chunk_on_device(std::size_t i) const noexcept { return chunk_dev_[i] != 0; }
  std::size_t promoted_chunks() const noexcept { return promoted_; }
  // Copies chunk i to a new VRAM page (on `stream`, waited for) and maps it in place. Throws on failure (the chunk
  // stays host-backed).
  void promote(std::size_t i, cudaStream_t_ptr stream);
  void demote(std::size_t i) noexcept;

 private:
  void release() noexcept;
  std::uint64_t va_ = 0;
  std::size_t size_ = 0, dev_ = 0, gran_ = 0, promoted_ = 0, chunk_ = 0;
  std::uint64_t handles_[2] = {0, 0};
  std::vector<std::uint64_t> chunk_dev_;   // per tail chunk: its VRAM handle (0 = host-backed)
  std::vector<std::uint64_t> chunk_host_;  // per tail chunk: its host pages (kept while promoted)
};

// A device-only virtual range with a stable address. grow() maps pages up to the requested
// byte offset without remapping existing pages. The caller orders use and rollback against
// its compute stream. Newly mapped contents are undefined.
class GrowableBuffer {
 public:
  GrowableBuffer() noexcept = default;
  explicit GrowableBuffer(std::size_t capacity);
  ~GrowableBuffer();
  GrowableBuffer(const GrowableBuffer&) = delete;
  GrowableBuffer& operator=(const GrowableBuffer&) = delete;
  GrowableBuffer(GrowableBuffer&& other) noexcept;
  GrowableBuffer& operator=(GrowableBuffer&& other) noexcept;

  void* data() const noexcept { return reinterpret_cast<void*>(va_); }
  std::size_t mapped_bytes() const noexcept { return mapped_; }
  std::size_t capacity_bytes() const noexcept { return capacity_; }
  std::size_t unmapped_bytes() const noexcept { return capacity_ > mapped_ ? capacity_ - mapped_ : 0; }
  void grow(std::size_t bytes);
  // Undo a growth to a previous mapped_bytes() value. No kernel may still use removed pages.
  void rollback(std::size_t previous) noexcept;

 private:
  struct Chunk {
    std::size_t bytes;
    std::uint64_t handle;
  };
  void release() noexcept;
  std::uint64_t va_ = 0;
  std::size_t capacity_ = 0, reserved_ = 0, mapped_ = 0, granularity_ = 0;
  int device_ = 0;
  std::vector<Chunk> chunks_;
};

}  // namespace ingine
