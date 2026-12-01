// RTX 5080 port: see vmm.h.
#include "core/vmm.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ingine {
namespace {

struct Driver {
  CUresult (*mem_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult (*mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*address_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
  CUresult (*address_free)(CUdeviceptr, size_t) = nullptr;
  CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
  CUresult (*granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
};

template <class F>
void resolve(const char* name, F& fn) {
  void* p = nullptr;
  cudaDriverEntryPointQueryResult q{};
  if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
      q != cudaDriverEntryPointSuccess || p == nullptr)
    throw std::runtime_error(std::string("TieredBuffer: cannot resolve ") + name);
  fn = reinterpret_cast<F>(p);
}

const Driver& driver() {
  static Driver d;
  static std::once_flag once;
  std::call_once(once, [] {
    cudaFree(nullptr);  // the primary context
    resolve("cuMemCreate", d.mem_create);
    resolve("cuMemRelease", d.mem_release);
    resolve("cuMemAddressReserve", d.address_reserve);
    resolve("cuMemAddressFree", d.address_free);
    resolve("cuMemMap", d.map);
    resolve("cuMemUnmap", d.unmap);
    resolve("cuMemSetAccess", d.set_access);
    resolve("cuMemGetAllocationGranularity", d.granularity);
  });
  return d;
}

int current_device() {
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

CUmemAllocationProp prop(bool host) {
  CUmemAllocationProp p{};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = host ? CU_MEM_LOCATION_TYPE_HOST : CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = host ? 0 : current_device();
  return p;
}

void check(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("TieredBuffer: ") + what + " failed (" + std::to_string(int(r)) + ")");
}

}  // namespace

std::size_t TieredBuffer::granularity() {
  const Driver& d = driver();
  const CUmemAllocationProp p = prop(false);
  size_t g = 0;
  check(d.granularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity");
  const CUmemAllocationProp h = prop(true);
  size_t gh = 0;
  check(d.granularity(&gh, &h, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity (host)");
  return std::max(g, gh);
}

namespace {
CUmemAccessDesc device_access() {
  CUmemAccessDesc a{};
  a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  a.location.id = current_device();
  a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return a;
}
}  // namespace

TieredBuffer::TieredBuffer(std::size_t bytes, std::size_t device_bytes) {
  if (bytes == 0) return;
  const Driver& d = driver();
  const std::size_t g = granularity();
  gran_ = g;
  size_ = (bytes + g - 1) / g * g;
  dev_ = std::min(size_, (device_bytes + g - 1) / g * g);
  CUdeviceptr va = 0;
  check(d.address_reserve(&va, size_, g, 0, 0), "cuMemAddressReserve");
  va_ = va;
  try {
    const CUmemAccessDesc a = device_access();
    if (dev_ > 0) {
      const CUmemAllocationProp p = prop(false);
      CUmemGenericAllocationHandle h = 0;
      check(d.mem_create(&h, dev_, &p, 0), "cuMemCreate (device)");
      handles_[0] = h;
      check(d.map(va, dev_, 0, h, 0), "cuMemMap (device)");
      check(d.set_access(va, dev_, &a, 1), "cuMemSetAccess");
    }
    if (size_ > dev_) {
      // one host allocation and mapping per chunk, so each can later be swapped for a VRAM copy (promote); the
      // driver does not map slices of one host allocation (CUDA_ERROR_NOT_SUPPORTED under WSL2)
      const CUmemAllocationProp p = prop(true);
      chunk_ = [g] {
        const char* e = std::getenv("INGINE_TIER_CHUNK_MIB");
        const std::size_t mib = std::size_t(std::clamp(e ? std::atoi(e) : 8, 2, 64));
        return std::max(g, (mib << 20) / g * g);
      }();
      chunk_dev_.assign((size_ - dev_ + chunk_ - 1) / chunk_, 0);
      chunk_host_.assign(chunk_dev_.size(), 0);
      // v4: the chunks are created by several threads (each driver call is a round trip to the host under WSL2;
      // ~1,700 chunks x 3 calls made model loading take seconds). INGINE_TIER_THREADS=1 restores the serial loop.
      const int threads = [] {
        const char* e = std::getenv("INGINE_TIER_THREADS");
        return std::clamp(e ? std::atoi(e) : 8, 1, 32);
      }();
      const std::size_t n = chunk_host_.size();
      std::atomic<std::size_t> next{0};
      std::atomic<bool> failed{false};
      std::string error;
      std::mutex error_mutex;
      auto work = [&] {
        for (std::size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < n;) {
          try {
            CUmemGenericAllocationHandle h = 0;
            const std::size_t cs = chunk_size(i);
            check(d.mem_create(&h, cs, &p, 0), "cuMemCreate (host)");
            chunk_host_[i] = h;
            check(d.map(va + dev_ + i * chunk_, cs, 0, h, 0), "cuMemMap (host)");
          } catch (const std::exception& ex) {
            std::lock_guard lock(error_mutex);
            if (!failed.exchange(true)) error = ex.what();
          }
        }
      };
      const int ctx_device = current_device();
      std::vector<std::thread> pool;
      for (int t = 1; t < std::min<int>(threads, int(std::max<std::size_t>(n / 16, 1))); ++t)
        pool.emplace_back([&, ctx_device] {
          cudaSetDevice(ctx_device);
          work();
        });
      work();
      for (std::thread& t : pool) t.join();
      if (failed) throw std::runtime_error(error);
      // access for the whole tail in one call (it spans the chunks' mappings); per chunk if the driver refuses
      if (d.set_access(va + dev_, size_ - dev_, &a, 1) != CUDA_SUCCESS)
        for (std::size_t i = 0; i < n; ++i)
          check(d.set_access(va + dev_ + i * chunk_, chunk_size(i), &a, 1), "cuMemSetAccess (host)");
    }
  } catch (...) {
    release();
    throw;
  }
}

void TieredBuffer::promote(std::size_t i, cudaStream_t_ptr stream) {
  if (i >= chunk_dev_.size()) throw std::out_of_range("TieredBuffer::promote: chunk out of range");
  if (chunk_dev_[i]) return;
  const Driver& d = driver();
  const std::size_t g = chunk_size(i);
  const CUdeviceptr at = va_ + dev_ + i * chunk_;
  // the copy goes through a scratch address (the chunk's own address keeps its host pages until the swap)
  static std::mutex scratch_mutex;
  static CUdeviceptr scratch = 0;
  static std::size_t scratch_bytes = 0;
  std::lock_guard lock(scratch_mutex);
  if (scratch_bytes < g) {
    if (scratch) d.address_free(scratch, scratch_bytes);
    scratch = 0;
    check(d.address_reserve(&scratch, g, gran_, 0, 0), "cuMemAddressReserve (tier scratch)");
    scratch_bytes = g;
  }
  const CUmemAllocationProp p = prop(false);
  CUmemGenericAllocationHandle h = 0;
  check(d.mem_create(&h, g, &p, 0), "cuMemCreate (tier)");
  const CUmemAccessDesc a = device_access();
  bool scratch_mapped = false;
  try {
    check(d.map(scratch, g, 0, h, 0), "cuMemMap (tier scratch)");
    scratch_mapped = true;
    check(d.set_access(scratch, g, &a, 1), "cuMemSetAccess (tier scratch)");
    if (cudaMemcpyAsync(reinterpret_cast<void*>(scratch), reinterpret_cast<void*>(at), g, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
      throw std::runtime_error("TieredBuffer::promote: copy failed");
    d.unmap(scratch, g);
    scratch_mapped = false;
    check(d.unmap(at, g), "cuMemUnmap (tier host chunk)");
  } catch (...) {
    if (scratch_mapped) d.unmap(scratch, g);
    d.mem_release(h);
    throw;
  }
  // the chunk is unmapped now: map the VRAM copy, or put the host pages back if that fails
  if (d.map(at, g, 0, h, 0) != CUDA_SUCCESS || d.set_access(at, g, &a, 1) != CUDA_SUCCESS) {
    d.unmap(at, g);
    d.mem_release(h);
    d.map(at, g, 0, chunk_host_[i], 0);
    d.set_access(at, g, &a, 1);
    throw std::runtime_error("TieredBuffer::promote: map failed");
  }
  chunk_dev_[i] = h;
  ++promoted_;
}

void TieredBuffer::demote(std::size_t i) noexcept {
  if (i >= chunk_dev_.size() || !chunk_dev_[i]) return;
  const Driver& d = driver();
  const std::size_t g = chunk_size(i);
  const CUdeviceptr at = va_ + dev_ + i * chunk_;
  const CUmemAccessDesc a = device_access();
  if (d.unmap(at, g) != CUDA_SUCCESS) return;
  d.mem_release(chunk_dev_[i]);
  chunk_dev_[i] = 0;
  --promoted_;
  d.map(at, g, 0, chunk_host_[i], 0);
  d.set_access(at, g, &a, 1);
}

void TieredBuffer::release() noexcept {
  if (va_ == 0) return;
  const Driver& d = driver();
  cudaDeviceSynchronize();
  if (handles_[0]) d.unmap(va_, dev_);
  for (std::size_t i = 0; i < chunk_host_.size(); ++i) {
    d.unmap(va_ + dev_ + i * chunk_, chunk_size(i));
    if (chunk_dev_[i]) d.mem_release(chunk_dev_[i]);
    if (chunk_host_[i]) d.mem_release(chunk_host_[i]);
  }
  chunk_dev_.clear();
  chunk_host_.clear();
  promoted_ = 0;
  for (std::uint64_t& h : handles_)
    if (h) d.mem_release(h), h = 0;
  d.address_free(va_, size_);
  va_ = 0;
  size_ = dev_ = 0;
}

TieredBuffer::~TieredBuffer() { release(); }

TieredBuffer::TieredBuffer(TieredBuffer&& o) noexcept
    : va_(std::exchange(o.va_, 0)), size_(std::exchange(o.size_, 0)), dev_(std::exchange(o.dev_, 0)),
      gran_(std::exchange(o.gran_, 0)), promoted_(std::exchange(o.promoted_, 0)), chunk_(std::exchange(o.chunk_, 0)),
      chunk_dev_(std::move(o.chunk_dev_)), chunk_host_(std::move(o.chunk_host_)) {
  handles_[0] = std::exchange(o.handles_[0], 0);
  handles_[1] = std::exchange(o.handles_[1], 0);
}

TieredBuffer& TieredBuffer::operator=(TieredBuffer&& o) noexcept {
  if (this != &o) {
    release();
    va_ = std::exchange(o.va_, 0);
    size_ = std::exchange(o.size_, 0);
    dev_ = std::exchange(o.dev_, 0);
    gran_ = std::exchange(o.gran_, 0);
    promoted_ = std::exchange(o.promoted_, 0);
    chunk_ = std::exchange(o.chunk_, 0);
    chunk_dev_ = std::move(o.chunk_dev_);
    chunk_host_ = std::move(o.chunk_host_);
    o.chunk_dev_.clear();
    o.chunk_host_.clear();
    handles_[0] = std::exchange(o.handles_[0], 0);
    handles_[1] = std::exchange(o.handles_[1], 0);
  }
  return *this;
}

GrowableBuffer::GrowableBuffer(std::size_t capacity) : capacity_(capacity), device_(current_device()) {
  if (capacity == 0) return;
  const Driver& d = driver();
  const CUmemAllocationProp p = prop(false);
  check(d.granularity(&granularity_, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity (elastic KV)");
  if (!granularity_ || capacity > std::numeric_limits<std::size_t>::max() - (granularity_ - 1))
    throw std::invalid_argument("elastic KV capacity cannot be page aligned");
  reserved_ = (capacity + (granularity_ - 1)) / granularity_ * granularity_;
  CUdeviceptr va = 0;
  check(d.address_reserve(&va, reserved_, granularity_, 0, 0), "cuMemAddressReserve (elastic KV)");
  va_ = va;
}

void GrowableBuffer::grow(std::size_t bytes) {
  if (bytes > capacity_) throw std::invalid_argument("elastic KV growth exceeds its reserved capacity");
  if (bytes <= mapped_) return;
  if (current_device() != device_) throw std::runtime_error("elastic KV must grow on its original CUDA device");
  const std::size_t end = (bytes + (granularity_ - 1)) / granularity_ * granularity_;
  const std::size_t size = end - mapped_;
  const CUdeviceptr base = va_ + mapped_;
  const Driver& d = driver();
  const CUmemAllocationProp p = prop(false);
  // Allocate bookkeeping first so no throwing host allocation follows a successful CUDA mapping.
  chunks_.reserve(chunks_.size() + 1);
  CUmemGenericAllocationHandle handle = 0;
  check(d.mem_create(&handle, size, &p, 0), "cuMemCreate (elastic KV)");
  bool mapped = false;
  try {
    check(d.map(base, size, 0, handle, 0), "cuMemMap (elastic KV)");
    mapped = true;
    CUmemAccessDesc a{};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a.location.id = device_;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(d.set_access(base, size, &a, 1), "cuMemSetAccess (elastic KV)");
  } catch (...) {
    if (mapped) d.unmap(base, size);
    d.mem_release(handle);
    throw;
  }
  chunks_.push_back({size, handle});
  mapped_ = end;
}

void GrowableBuffer::rollback(std::size_t previous) noexcept {
  if (previous >= mapped_) return;
  const Driver& d = driver();
  while (!chunks_.empty()) {
    const Chunk chunk = chunks_.back();
    const std::size_t start = mapped_ - chunk.bytes;
    if (start < previous || d.unmap(va_ + start, chunk.bytes) != CUDA_SUCCESS) return;
    d.mem_release(chunk.handle);
    chunks_.pop_back();
    mapped_ = start;
  }
}

void GrowableBuffer::release() noexcept {
  if (!va_) return;
  const Driver& d = driver();
  rollback(0);
  d.address_free(va_, reserved_);
  va_ = 0;
  capacity_ = reserved_ = mapped_ = granularity_ = 0;
}

GrowableBuffer::~GrowableBuffer() { release(); }

GrowableBuffer::GrowableBuffer(GrowableBuffer&& other) noexcept { *this = std::move(other); }

GrowableBuffer& GrowableBuffer::operator=(GrowableBuffer&& other) noexcept {
  if (this != &other) {
    release();
    va_ = std::exchange(other.va_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    reserved_ = std::exchange(other.reserved_, 0);
    granularity_ = std::exchange(other.granularity_, 0);
    mapped_ = std::exchange(other.mapped_, 0);
    device_ = other.device_;
    chunks_ = std::move(other.chunks_);
  }
  return *this;
}

}  // namespace ingine

namespace ingine {
std::size_t TieredBuffer::promoted_bytes() const noexcept {
  std::size_t n = 0;
  for (std::size_t i = 0; i < chunk_dev_.size(); ++i)
    if (chunk_dev_[i]) n += chunk_size(i);
  return n;
}
}  // namespace ingine
