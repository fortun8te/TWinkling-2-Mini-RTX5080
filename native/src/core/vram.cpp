#include "core/vram.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <mutex>

namespace ingine {
namespace {

struct NvmlMemory {
  unsigned long long total, free, used;
};

struct Nvml {
  bool ok = false;
  void* device = nullptr;
  int (*get_memory)(void*, NvmlMemory*) = nullptr;
};

const Nvml& nvml() {
  static Nvml n;
  static std::once_flag once;
  std::call_once(once, [] {
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return;
    auto init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
    auto by_index = reinterpret_cast<int (*)(unsigned, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto by_pci = reinterpret_cast<int (*)(const char*, void**)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    n.get_memory = reinterpret_cast<int (*)(void*, NvmlMemory*)>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
    if (!init || !by_index || !n.get_memory || init() != 0) return;
    int dev = 0;
    cudaGetDevice(&dev);
    char bus[32] = {};
    void* h = nullptr;
    if (by_pci && cudaDeviceGetPCIBusId(bus, sizeof bus, dev) == cudaSuccess && by_pci(bus, &h) == 0) {
      n.device = h;
    } else if (by_index(unsigned(dev), &h) == 0) {
      n.device = h;
    }
    NvmlMemory m{};
    n.ok = n.device && n.get_memory(n.device, &m) == 0 && m.total > 0;
  });
  return n;
}

}  // namespace

bool vram_from_nvml() { return nvml().ok; }

std::size_t vram_free_bytes() {
  const Nvml& n = nvml();
  if (n.ok) {
    NvmlMemory m{};
    if (n.get_memory(n.device, &m) == 0) return std::size_t(m.free);
  }
  std::size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return free;
}

}  // namespace ingine
