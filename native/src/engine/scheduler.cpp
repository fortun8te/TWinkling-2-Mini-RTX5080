#include "engine/scheduler.h"

#include "engine/log.h"

#include <cxxabi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <span>
#include <typeinfo>
#include <utility>

namespace ingine::engine {
namespace {

// uuid.uuid4().hex: 32 random hex digits.
std::string random_hex32() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (uint64_t(std::random_device{}()) << 32)};
  char buf[33];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng()));
  return buf;
}

std::string type_name(const std::exception& e) {
  int status = 0;
  char* name = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
  std::string out = status == 0 && name ? name : typeid(e).name();
  std::free(name);
  return out;
}

}  // namespace

Job::Job(std::vector<int32_t> prompt_ids_, int max_new_tokens_, model::Sampling sampling_,
         std::vector<model::PromptImage> images_)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_)),
      images(std::move(images_)),
      max_new_tokens(max_new_tokens_),
      sampling(sampling_),
      t_submit(Clock::now()) {}

std::optional<Clock::time_point> Job::t_start() const {
  std::lock_guard lock(mutex_);
  return t_start_;
}

std::optional<model::GenerateStats> Job::stats() const {
  std::lock_guard lock(mutex_);
  return stats_;
}

void Job::set_stats(const model::GenerateStats& st) {
  std::lock_guard lock(mutex_);
  stats_ = st;
}

JobBatch Job::take(Clock::duration timeout) {
  std::unique_lock lock(mutex_);
  cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_ || end_; });
  JobBatch batch;
  batch.tokens.assign(tokens_.begin(), tokens_.end());
  tokens_.clear();
  // The failure and the end are reported once, after every token pushed before them.
  batch.failure = std::exchange(failure_, std::nullopt);
  batch.end = std::exchange(end_, false);
  return batch;
}

void Job::started() {
  std::lock_guard lock(mutex_);
  t_start_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return;
  {
    std::lock_guard lock(mutex_);
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  }
  cv_.notify_all();
}

void Job::fail(std::string message) {
  {
    std::lock_guard lock(mutex_);
    failure_ = std::move(message);
  }
  cv_.notify_all();
}

void Job::finish() {
  {
    std::lock_guard lock(mutex_);
    end_ = true;
  }
  cv_.notify_all();
}

Scheduler::Scheduler(model::Generator& generator, std::vector<int32_t> stop_ids, int max_queue)
    : generator_(generator),
      stop_list_(std::move(stop_ids)),
      stop_ids_(stop_list_.begin(), stop_list_.end()),
      max_queue_(max_queue),
      short_slot_ctx_(std::max(0, generator.short_slot_ctx())),
      yield_chunk_(std::max(1, generator.read_yield_chunk())),
      yield_share_(std::clamp(generator.read_yield_share(), 1, 90)) {
  generator_.on_prefill_start = [this](int reused, int prompt) {
    prefill_counted_ = true;
    counters_.prompt_tokens.fetch_add(std::uint64_t(prompt), std::memory_order_relaxed);
    counters_.reused_tokens.fetch_add(std::uint64_t(reused), std::memory_order_relaxed);
  };
  generator_.on_prefill_chunk = [this](int tokens) {
    counters_.prefilled_tokens.fetch_add(std::uint64_t(tokens), std::memory_order_relaxed);
  };
  generator_.is_prefill_cancelled = [this]() -> bool {
    std::lock_guard lock(mutex_);
    return closed_ || (active_ && active_->cancelled());
  };
  if (short_slot_ctx_ > 0) {
    generator_.should_yield_prefill = [this]() -> bool { return has_short_work(); };
    generator_.on_prefill_yield = [this](double chunk_sec) { service_short_slot(chunk_sec, false); };
  }
  thread_ = std::thread([this] { loop(); });
}

// Generators without the prefill hooks (FakeGenerator): count the prompt when the request ends.
void Scheduler::count_prompt(const model::GenerateStats& st) {
  constexpr auto r = std::memory_order_relaxed;
  counters_.prompt_tokens.fetch_add(std::uint64_t(st.prompt_tokens), r);
  counters_.reused_tokens.fetch_add(std::uint64_t(st.reused_tokens), r);
  counters_.prefilled_tokens.fetch_add(std::uint64_t(std::max(0, st.prompt_tokens - st.reused_tokens)), r);
}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
  {
    std::lock_guard lock(mutex_);
    const int running = (active_ != nullptr) + (short_active_ != nullptr);
    if (closed_ || int(waiting_.size()) + running > max_queue_) {
      counters_.rejected.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    waiting_.push_back(std::move(job));
  }
  cv_.notify_all();
  return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
  job->withdrawn_.store(true, std::memory_order_release);
  job->cancel();
  std::lock_guard lock(mutex_);
  auto it = std::find(waiting_.begin(), waiting_.end(), job);
  if (it != waiting_.end()) waiting_.erase(it);
}

SchedulerStats Scheduler::stats() const {
  std::lock_guard lock(mutex_);
  const int running = (active_ != nullptr) + (short_active_ != nullptr);
  return {int(waiting_.size()), running > 0, running, max_queue_};
}

void Scheduler::close() {
  {
    std::lock_guard lock(mutex_);
    closed_ = true;
    for (auto& job : waiting_) {
      job->cancel();
      job->fail("server shutting down");
      job->finish();
    }
    waiting_.clear();
    if (active_) active_->cancel();
    if (short_active_) short_active_->cancel();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  generator_.on_prefill_start = nullptr;
  generator_.on_prefill_chunk = nullptr;
  generator_.is_prefill_cancelled = nullptr;
  generator_.should_yield_prefill = nullptr;
  generator_.on_prefill_yield = nullptr;
}

bool Scheduler::is_short_eligible(const Job& job) const {
  if (short_slot_ctx_ <= 0) return false;
  if (job.cancelled() || !job.images.empty() || job.prompt_ids.empty()) return false;
  const std::int64_t total = std::int64_t(job.prompt_ids.size()) + std::int64_t(std::max(0, job.max_new_tokens));
  return total <= std::int64_t(short_slot_ctx_);
}

bool Scheduler::has_short_work() const {
  if (short_slot_ctx_ <= 0) return false;
  std::lock_guard lock(mutex_);
  if (closed_) return false;
  if (short_active_ != nullptr) return true;
  for (const auto& j : waiting_) {
    if (is_short_eligible(*j)) return true;
  }
  return false;
}

void Scheduler::service_short_slot(double chunk_sec, bool drain_all) {
  if (short_slot_ctx_ <= 0) return;
  if (!drain_all) counters_.short_slot_yields.fetch_add(1, std::memory_order_relaxed);
  const double budget_sec = std::max(0.0, chunk_sec * (double(yield_share_) / 100.0));
  const Clock::time_point t0 = Clock::now();
  std::vector<int32_t> out;

  auto finish_short = [&](std::shared_ptr<Job>& sjob) {
    sjob->finish();
    std::lock_guard lock(mutex_);
    short_active_ = nullptr;
  };

  for (int steps = 0;; ++steps) {
    std::shared_ptr<Job> sjob;
    bool newly_admitted = false;
    {
      std::lock_guard lock(mutex_);
      if (closed_ && !short_active_) break;
      if (!short_active_ && !drain_all) {
        auto it = std::find_if(waiting_.begin(), waiting_.end(),
                               [&](const std::shared_ptr<Job>& j) { return is_short_eligible(*j); });
        if (it != waiting_.end()) {
          short_active_ = *it;
          waiting_.erase(it);
          newly_admitted = true;
        }
      }
      sjob = short_active_;
    }
    if (!sjob) break;

    if (newly_admitted) {
      sjob->started();
      short_emitted_ = 0;
      short_first_ = true;
      counters_.short_slot_requests.fetch_add(1, std::memory_order_relaxed);
      try {
        generator_.short_begin(sjob->prompt_ids, sjob->max_new_tokens, sjob->sampling, stop_list_);
      } catch (const std::exception& e) {
        server_log().error("short slot failed to start: {}: {}", type_name(e), e.what());
        counters_.failed.fetch_add(1, std::memory_order_relaxed);
        sjob->fail("generation failed: " + type_name(e) + ": " + e.what());
        finish_short(sjob);
        if (drain_all) break;
        continue;
      } catch (...) {
        server_log().error("short slot failed to start: unknown exception");
        counters_.failed.fetch_add(1, std::memory_order_relaxed);
        sjob->fail("generation failed: unknown exception");
        finish_short(sjob);
        if (drain_all) break;
        continue;
      }
    }

    if (sjob->cancelled()) {
      generator_.short_cancel();
      if (sjob->withdrawn_.load(std::memory_order_acquire))
        counters_.cancelled.fetch_add(1, std::memory_order_relaxed);
      finish_short(sjob);
      if (drain_all) break;
      continue;
    }

    model::ShortStepResult step;
    try {
      step = generator_.short_step(yield_chunk_);
    } catch (const std::exception& e) {
      generator_.short_cancel();
      server_log().error("short slot step failed: {}: {}", type_name(e), e.what());
      counters_.failed.fetch_add(1, std::memory_order_relaxed);
      sjob->fail("generation failed: " + type_name(e) + ": " + e.what());
      finish_short(sjob);
      if (drain_all) break;
      continue;
    } catch (...) {
      generator_.short_cancel();
      server_log().error("short slot step failed: unknown exception");
      counters_.failed.fetch_add(1, std::memory_order_relaxed);
      sjob->fail("generation failed: unknown exception");
      finish_short(sjob);
      if (drain_all) break;
      continue;
    }

    bool done = step.done;
    if (!step.tokens.empty()) {
      out.clear();
      for (int32_t tok : step.tokens) {
        if (sjob->cancelled()) {
          done = true;
          break;
        }
        out.push_back(tok);
        ++short_emitted_;
        if (stop_ids_.contains(tok) || short_emitted_ >= sjob->max_new_tokens || sjob->cancelled()) {
          done = true;
          break;
        }
      }
      if (!out.empty()) {
        if (short_first_) {
          short_first_ = false;
          const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - sjob->t_submit);
          counters_.ttft_micros.fetch_add(std::uint64_t(us.count()), std::memory_order_relaxed);
          counters_.ttft_count.fetch_add(1, std::memory_order_relaxed);
        }
        counters_.generation_tokens.fetch_add(out.size(), std::memory_order_relaxed);
        sjob->push(out);
      }
      if (done && !step.done) generator_.short_cancel();
    }

    if (done) {
      sjob->set_stats(step.stats);
      constexpr auto r = std::memory_order_relaxed;
      count_prompt(step.stats);
      counters_.prefill_micros.fetch_add(std::uint64_t(step.stats.prefill_seconds * 1e6), r);
      counters_.decode_micros.fetch_add(std::uint64_t(step.stats.decode_seconds * 1e6), r);
      if (sjob->withdrawn_.load(std::memory_order_acquire))
        counters_.cancelled.fetch_add(1, r);
      else
        counters_.completed.fetch_add(1, r);
      server_log().info("{}: slot=short reuse={} reused={} prefilled={} prefill={:.3f}s decode={:.3f}s", sjob->id,
                        model::to_string(step.stats.reuse), step.stats.reused_tokens,
                        step.stats.prompt_tokens - step.stats.reused_tokens, step.stats.prefill_seconds,
                        step.stats.decode_seconds);
      finish_short(sjob);
      if (drain_all) break;
    }

    if (!drain_all) {
      const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
      if (elapsed >= budget_sec) break;
    }
  }
}

void Scheduler::loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !waiting_.empty() || short_active_ != nullptr || closed_; });
      if (closed_) {
        if (short_active_) {
          auto sjob = short_active_;
          lock.unlock();
          generator_.short_cancel();
          if (sjob->withdrawn_.load(std::memory_order_acquire))
            counters_.cancelled.fetch_add(1, std::memory_order_relaxed);
          sjob->finish();
          lock.lock();
          short_active_ = nullptr;
        }
        return;
      }
      if (short_active_) {
        lock.unlock();
        service_short_slot(0.0, true);
        continue;
      }
      job = active_ = waiting_.front();
      waiting_.pop_front();
    }
    run(*job);
    if (job->withdrawn_.load(std::memory_order_acquire))
      counters_.cancelled.fetch_add(1, std::memory_order_relaxed);
    job->finish();
    {
      std::lock_guard lock(mutex_);
      active_ = nullptr;
    }
    // If a short-slot job was admitted during Slot 0's prefill and still has tokens left, drain it now.
    bool has_short = false;
    {
      std::lock_guard lock(mutex_);
      has_short = (short_active_ != nullptr);
    }
    if (has_short) service_short_slot(0.0, true);
  }
}

void Scheduler::run(Job& job) {
  if (job.cancelled()) return;
  job.started();
  int n = 0;
  bool first = true;
  prefill_counted_ = false;
  std::vector<int32_t> out;
  const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
    out.clear();
    bool more = true;
    for (int32_t tok : tokens) {
      if (job.cancelled()) {
        more = false;
        break;
      }
      out.push_back(tok);
      ++n;
      if (stop_ids_.contains(tok) || n >= job.max_new_tokens || job.cancelled()) {
        more = false;
        break;
      }
    }
    if (!out.empty()) {
      if (first) {
        first = false;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - job.t_submit);
        counters_.ttft_micros.fetch_add(std::uint64_t(us.count()), std::memory_order_relaxed);
        counters_.ttft_count.fetch_add(1, std::memory_order_relaxed);
      }
      counters_.generation_tokens.fetch_add(out.size(), std::memory_order_relaxed);
    }
    job.push(out);
    return more;
  };
  try {
    const model::GenerateStats st = generator_.generate(model::Prompt{job.prompt_ids, job.images}, job.max_new_tokens,
                                                        job.sampling, stop_list_, on_tokens);
    job.set_stats(st);
    {
      auto& c = counters_;
      constexpr auto r = std::memory_order_relaxed;
      if (!prefill_counted_) count_prompt(st);  // generators without the hooks (FakeGenerator)
      c.image_tokens.fetch_add(std::uint64_t(st.image_tokens), r);
      c.images_encoded.fetch_add(std::uint64_t(st.images_encoded), r);
      c.image_cache_hits.fetch_add(std::uint64_t(st.images_cached), r);
      c.spec_rounds.fetch_add(std::uint64_t(st.spec_rounds), r);
      c.spec_drafted.fetch_add(std::uint64_t(st.spec_drafted), r);
      c.spec_accepted.fetch_add(std::uint64_t(st.spec_accepted), r);
      c.prefill_micros.fetch_add(std::uint64_t(st.prefill_seconds * 1e6), r);
      c.decode_micros.fetch_add(std::uint64_t(st.decode_seconds * 1e6), r);
      if (!job.withdrawn_.load(std::memory_order_acquire)) c.completed.fetch_add(1, r);
    }
    // prefix reuse of the prompt: the path, the tokens reused and prefilled, the prefill time
    server_log().info("{}: reuse={} reused={} prefilled={} prefill={:.3f}s", job.id, model::to_string(st.reuse),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.prefill_seconds);
    if (st.spec_rounds)
      server_log().info("{}: draft_rounds={} draft_accepted={} suffix_rounds={} suffix_accepted={} native_decode={:.3f}s",
                        job.id, st.spec_rounds, st.spec_accepted, st.spec_suffix_rounds, st.spec_suffix_accepted,
                        st.decode_seconds);
    if (!st.spec_trace.empty()) {
      double verify_ms = 0, draft_ms = 0;
      std::array<int, 9> widths{};
      for (const auto& round : st.spec_trace) {
        verify_ms += round.verify_ms;
        draft_ms += round.draft_ms;
        if (round.width > 0 && round.width < int(widths.size())) ++widths[round.width];
      }
      server_log().info("{}: spec_profile rounds={} verify_total_ms={:.3f} draft_total_ms={:.3f} width_1={} width_2={} width_4={} width_8={}",
                        job.id, st.spec_trace.size(), verify_ms, draft_ms, widths[1], widths[2], widths[4], widths[8]);
    }
    if (const auto& routes = st.expert_routes; routes.rounds) {
      server_log().info("{}: expert_profile rounds={} device_pairs={} host_pairs={} invalid_pairs={} "
                        "committed_device_pairs={} committed_host_pairs={} host_logical_bytes={} host_unique_logical_bytes={}",
                        job.id, routes.rounds, routes.device_pairs, routes.host_pairs, routes.invalid_pairs,
                        routes.committed_device_pairs, routes.committed_host_pairs, routes.host_logical_bytes,
                        routes.host_unique_logical_bytes);
    }
    if (!job.images.empty()) {  // images: all of the prompt, those encoded now, cache hits, ViT time
      server_log().info("{}: images={} image_tokens={} encoded={} cached={} vit={:.3f}s", job.id, job.images.size(),
                        st.image_tokens, st.images_encoded, st.images_cached, st.vision_seconds);
    }
  } catch (const std::exception& e) {  // report to the client instead of killing the worker
    server_log().error("generator failed: {}: {}", type_name(e), e.what());
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    job.fail("generation failed: " + type_name(e) + ": " + e.what());
  } catch (...) {
    server_log().error("generator failed: unknown exception");
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    job.fail("generation failed: unknown exception");
  }
}

}  // namespace ingine::engine
