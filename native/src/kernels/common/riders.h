// Batched decode ("riders"): rows [split, split + n) of a decode call are single rows of other sequences, each
// continuing its own short-conv state (fp32 [3, C], oldest input first). Rows [0, split) belong to the main
// sequence (split == 0: a call without main rows). Passed by value to the conv epilogues of proj_conv and moe_down.
#pragma once

namespace ingine::kernels {

inline constexpr int kMaxRiders = 7;  // a decode call holds at most 8 rows

struct RiderConv {
  int split = 0;
  int n = 0;  // 0: one sequence (no riders)
  float* state[kMaxRiders] = {};
};

}  // namespace ingine::kernels
