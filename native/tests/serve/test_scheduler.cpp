// Scheduler unit tests with a generator that emits several tokens per callback (like a speculative round):
// the scheduler must cut a batch at a stop id, at max_new_tokens and on cancellation, run jobs in FIFO order,
// bound the waiting list and report generator failures.
#include "engine/scheduler.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using ingine::engine::Job;
using ingine::engine::JobBatch;
using ingine::engine::Scheduler;
using ingine::model::GenerateStats;
using ingine::model::Sampling;

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

// Emits tokens 100, 101, ... in rounds of `round` tokens until on_tokens refuses; throws if prompt[0] < 0.
class RoundGenerator final : public ingine::model::Generator {
 public:
  explicit RoundGenerator(int round, std::chrono::milliseconds pause = {}) : round_(round), pause_(pause) {}
  std::string model_id() const override { return "round"; }
  int max_model_len() const override { return 1 << 20; }
  GenerateStats generate(std::span<const int32_t> prompt, int, const Sampling&, std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    if (!prompt.empty() && prompt[0] < 0) throw std::invalid_argument("prompt does not fit");
    order.push_back(prompt.empty() ? -1 : prompt[0]);
    for (int32_t next = 100;; next += round_) {
      std::vector<int32_t> toks;
      for (int i = 0; i < round_; ++i) toks.push_back(next + i);
      if (pause_.count()) std::this_thread::sleep_for(pause_);
      if (!on_tokens(toks)) break;
    }
    return {};
  }
  std::vector<int32_t> order;

 private:
  int round_;
  std::chrono::milliseconds pause_;
};

std::vector<int32_t> drain(Job& job, std::optional<std::string>* failure = nullptr) {
  std::vector<int32_t> out;
  for (;;) {
    JobBatch b = job.take(std::chrono::seconds(5));
    out.insert(out.end(), b.tokens.begin(), b.tokens.end());
    if (b.failure && failure) *failure = b.failure;
    if (b.end) return out;
    if (b.empty()) throw std::runtime_error("timeout");
  }
}

void test_cuts() {
  RoundGenerator gen(4);
  Scheduler s(gen, {105}, 4);
  auto stop = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
  CHECK(s.submit(stop));
  CHECK((drain(*stop) == std::vector<int32_t>{100, 101, 102, 103, 104, 105}));  // stop id mid-round
  auto len = std::make_shared<Job>(std::vector<int32_t>{2}, 3, Sampling{});
  CHECK(s.submit(len));
  CHECK((drain(*len) == std::vector<int32_t>{100, 101, 102}));  // max_new_tokens mid-round
  CHECK(len->t_start().has_value());
}

void test_cancel_fifo_bound() {
  RoundGenerator gen(2, std::chrono::milliseconds(5));
  Scheduler s(gen, {}, 1);
  auto a = std::make_shared<Job>(std::vector<int32_t>{1}, 1000000, Sampling{});
  auto b = std::make_shared<Job>(std::vector<int32_t>{2}, 2, Sampling{});
  auto c = std::make_shared<Job>(std::vector<int32_t>{3}, 2, Sampling{});
  CHECK(s.submit(a));
  while (!s.stats().running) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(s.submit(b));
  CHECK(!s.submit(c));  // running + 1 waiting > max_queue 1
  CHECK(s.stats().waiting == 1 && s.stats().max_queue == 1);
  s.withdraw(b);  // never runs
  CHECK(s.stats().waiting == 0);
  CHECK(s.submit(c));
  a->cancel();
  CHECK(drain(*a).size() < 1000);
  CHECK(drain(*c).size() == 2);
  CHECK((gen.order == std::vector<int32_t>{1, 3}));
}

void test_failure_and_close() {
  RoundGenerator gen(1, std::chrono::milliseconds(2));
  Scheduler s(gen, {}, 4);
  auto bad = std::make_shared<Job>(std::vector<int32_t>{-1}, 5, Sampling{});
  CHECK(s.submit(bad));
  std::optional<std::string> failure;
  CHECK(drain(*bad, &failure).empty());
  CHECK(failure && failure->find("generation failed: std::invalid_argument: prompt does not fit") == 0);
  auto running = std::make_shared<Job>(std::vector<int32_t>{1}, 1000000, Sampling{});
  auto waiting = std::make_shared<Job>(std::vector<int32_t>{2}, 5, Sampling{});
  CHECK(s.submit(running));
  CHECK(s.submit(waiting));
  s.close();
  failure.reset();
  CHECK(drain(*waiting, &failure).empty() && failure == "server shutting down");
  CHECK(drain(*running).size() < 1000000);
  CHECK(!s.submit(std::make_shared<Job>(std::vector<int32_t>{3}, 1, Sampling{})));
}

// Fake dual-slot resumable generator modelling chunked-prefill yielding + a bounded short slot.
class YieldingGenerator final : public ingine::model::Generator {
 public:
  YieldingGenerator(int short_ctx, int yield_chunk, int full_chunk)
      : short_ctx_(short_ctx), yield_chunk_(yield_chunk), full_chunk_(full_chunk) {}

  std::string model_id() const override { return "yielding"; }
  int max_model_len() const override { return 1 << 20; }
  int read_yield_chunk() const override { return yield_chunk_; }
  int read_yield_share() const override { return 50; }
  bool supports_images() const override { return true; }

  GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return generate(ingine::model::Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const ingine::model::Prompt& full_prompt, int max_new_tokens, const Sampling&,
                         std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    const int n = int(full_prompt.ids.size());
    GenerateStats st;
    st.prompt_tokens = n;
    if (on_prefill_start) on_prefill_start(0, n);
    int s = 0;
    while (s < n) {
      if (is_prefill_cancelled && is_prefill_cancelled()) {
        main_prefill_aborted.store(true, std::memory_order_release);
        main_prefilled_at_abort.store(s, std::memory_order_release);
        return st;
      }
      const bool yielding = should_yield_prefill && should_yield_prefill(1 << 20);
      const int T = std::min(yielding ? yield_chunk_ : full_chunk_, n - s);
      if (yielding) observed_yield_chunk.store(T, std::memory_order_release);
      std::this_thread::sleep_for(std::chrono::milliseconds(12));
      s += T;
      main_prefilled.store(s, std::memory_order_release);
      if (on_prefill_chunk) on_prefill_chunk(T);
      if (s < n && should_yield_prefill && should_yield_prefill(1 << 20) && on_prefill_yield) {
        on_prefill_yield(0.012);
      }
    }
    main_prefill_done.store(true, std::memory_order_release);
    const int base = full_prompt.ids.empty() ? 0 : full_prompt.ids[0] * 1000;
    for (int i = 0; i < max_new_tokens; ++i) {
      const int32_t tok[1] = {base + i};
      if (!on_tokens(tok)) break;
    }
    return st;
  }

  // one rider slot; prompts of up to short_ctx tokens are eligible (the scheduler keeps 1024 rows for the answer)
  int rider_slots() const override { return 1; }
  int rider_ctx() const override { return short_ctx_ + 1024; }

  bool rider_begin(int, std::span<const int32_t> prompt, int max_new_tokens, const Sampling&,
                   std::span<const int32_t>) override {
    short_tag_ = prompt.empty() ? 0 : prompt[0];
    short_prompt_len_ = int(prompt.size());
    short_budget_ = max_new_tokens;
    short_emitted_ = 0;
    short_active_ = true;
    prefilling_ = true;
    finished_ = false;
    pending_.clear();
    short_begins.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  bool rider_prefilling(int) const override { return short_active_ && prefilling_; }

  ingine::model::ShortStepResult rider_prefill(int id, int) override {
    prefilling_ = false;
    emit();
    return rider_take(id);
  }

  bool rider_round() override {
    if (!short_active_ || prefilling_ || finished_) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    emit();
    return true;
  }

  ingine::model::ShortStepResult rider_take(int) override {
    ingine::model::ShortStepResult r;
    r.tokens = std::move(pending_);
    pending_.clear();
    r.done = finished_ || !short_active_;
    if (r.done) {
      r.stats.prompt_tokens = short_prompt_len_;
      r.stats.generated_tokens = short_emitted_;
      short_active_ = false;
    }
    return r;
  }

  void rider_cancel(int) noexcept override {
    if (short_active_) short_cancels.fetch_add(1, std::memory_order_relaxed);
    short_active_ = false;
    short_tag_ = -1;
    short_emitted_ = 0;
    pending_.clear();
  }

  std::atomic<int> main_prefilled{0};
  std::atomic<int> observed_yield_chunk{0};
  std::atomic<bool> main_prefill_done{false};
  std::atomic<bool> main_prefill_aborted{false};
  std::atomic<int> main_prefilled_at_abort{0};
  std::atomic<int> short_begins{0};
  std::atomic<int> short_cancels{0};

 private:
  int short_ctx_, yield_chunk_, full_chunk_;
  int short_tag_ = -1, short_prompt_len_ = 0, short_budget_ = 0, short_emitted_ = 0;
  bool short_active_ = false, prefilling_ = false, finished_ = false;
  std::vector<int32_t> pending_;
  void emit() {
    pending_.push_back(short_tag_ * 100 + short_emitted_);
    if (++short_emitted_ >= short_budget_) finished_ = true;
  }
};

void test_chunked_prefill_yield_interleaving() {
  YieldingGenerator gen(/*short_ctx=*/256, /*yield_chunk=*/128, /*full_chunk=*/512);
  Scheduler s(gen, {}, 4);
  std::vector<int32_t> long_prompt(1536, 7);
  auto long_job = std::make_shared<Job>(long_prompt, 3, Sampling{});
  // long enough that the rider needs several yields (each yield runs rider rounds within its time share)
  auto short_job = std::make_shared<Job>(std::vector<int32_t>{4, 4, 4}, 8, Sampling{});
  CHECK(s.submit(long_job));
  while (gen.main_prefilled.load(std::memory_order_acquire) == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(s.submit(short_job));
  const auto short_toks = drain(*short_job);
  const bool long_still_prefilling_when_short_done = !gen.main_prefill_done.load(std::memory_order_acquire);
  CHECK(long_still_prefilling_when_short_done);  // short request completed BEFORE long prefill finished!
  CHECK((short_toks == std::vector<int32_t>{400, 401, 402, 403, 404, 405, 406, 407}));
  CHECK(gen.observed_yield_chunk.load(std::memory_order_acquire) == 128);
  const auto long_toks = drain(*long_job);
  CHECK((long_toks == std::vector<int32_t>{7000, 7001, 7002}));
  CHECK(s.counters().short_slot_yields.load() >= 1);
  CHECK(s.counters().short_slot_requests.load() == 1);
}

void test_mid_prefill_cancel_and_short_drain() {
  YieldingGenerator gen(/*short_ctx=*/256, /*yield_chunk=*/128, /*full_chunk=*/256);
  Scheduler s(gen, {}, 4);
  std::vector<int32_t> long_prompt(4096, 9);
  auto long_job = std::make_shared<Job>(long_prompt, 5, Sampling{});
  auto short_job = std::make_shared<Job>(std::vector<int32_t>{5, 5}, 6, Sampling{});
  CHECK(s.submit(long_job));
  while (gen.main_prefilled.load(std::memory_order_acquire) == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(s.submit(short_job));
  while (gen.short_begins.load(std::memory_order_acquire) == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  // Cancel long prefill mid-flight while short job is mid-decode: long aborts early, short finishes cleanly.
  s.withdraw(long_job);
  CHECK(drain(*long_job).empty());
  CHECK(gen.main_prefill_aborted.load(std::memory_order_acquire));
  CHECK(gen.main_prefilled_at_abort.load(std::memory_order_acquire) < 4096);
  const auto short_toks = drain(*short_job);
  CHECK((short_toks == std::vector<int32_t>{500, 501, 502, 503, 504, 505}));
  // Follow-up job runs cleanly with zero bleed.
  auto after = std::make_shared<Job>(std::vector<int32_t>{2, 2}, 2, Sampling{});
  CHECK(s.submit(after));
  CHECK((drain(*after) == std::vector<int32_t>{2000, 2001}));
}

void test_short_cancel_no_bleed_and_eligibility() {
  YieldingGenerator gen(/*short_ctx=*/128, /*yield_chunk=*/128, /*full_chunk=*/256);
  Scheduler s(gen, {}, 4);
  std::vector<int32_t> long_prompt(3072, 3);
  auto long_job = std::make_shared<Job>(long_prompt, 2, Sampling{});
  auto short_cancelled = std::make_shared<Job>(std::vector<int32_t>{6}, 50, Sampling{});
  auto short_next = std::make_shared<Job>(std::vector<int32_t>{8}, 3, Sampling{});
  auto oversized = std::make_shared<Job>(std::vector<int32_t>(200, 11), 2, Sampling{});
  CHECK(s.submit(long_job));
  while (gen.main_prefilled.load(std::memory_order_acquire) == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(s.submit(oversized));        // > short_slot_ctx=128: must wait for Slot 0
  CHECK(s.submit(short_cancelled));  // eligible for short slot; we will cancel mid-decode
  // Wait for first token from short_cancelled, then cancel it.
  JobBatch first = short_cancelled->take(std::chrono::seconds(5));
  CHECK(!first.tokens.empty() && first.tokens[0] == 600);
  s.withdraw(short_cancelled);
  (void)drain(*short_cancelled);
  CHECK(gen.short_cancels.load(std::memory_order_acquire) >= 1);
  // Submit a second short job while long_job is still prefilling: must get clean tokens (800..802), zero bleed!
  CHECK(s.submit(short_next));
  CHECK((drain(*short_next) == std::vector<int32_t>{800, 801, 802}));
  CHECK((drain(*long_job) == std::vector<int32_t>{3000, 3001}));
  CHECK((drain(*oversized) == std::vector<int32_t>{11000, 11001}));
}

}  // namespace

int main() {
  test_cuts();
  test_cancel_fifo_bound();
  test_failure_and_close();
  test_chunked_prefill_yield_interleaving();
  test_mid_prefill_cancel_and_short_drain();
  test_short_cancel_no_bleed_and_eligibility();
  std::printf(g_failures ? "FAILED (%d checks)\n" : "ok\n", g_failures);
  return g_failures ? 1 : 0;
}
