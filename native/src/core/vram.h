// Free device memory as the whole system sees it (NVML: under WSL2 this is the Windows/WDDM view, which
// cudaMemGetInfo understates by several hundred MiB). Falls back to cudaMemGetInfo when NVML is unavailable.
#pragma once

#include <cstddef>

namespace ingine {

// Bytes of device memory free on the current device; 0 if nothing can be queried.
std::size_t vram_free_bytes();
// True when vram_free_bytes() comes from NVML.
bool vram_from_nvml();

}  // namespace ingine
