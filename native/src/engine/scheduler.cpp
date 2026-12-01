#include "engine/scheduler.h"

#include "engine/log.h"

#include <spdlog/fmt/fmt.h>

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
      rider_slots_(std::max(0, generator.rider_slots())),
      rider_ctx_(std::max(0, generator.rider_ctx())),
      riders_(std::size_t(rider_slots_)),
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
  if (rider_slots_ > 0) {
    // a main prefill pauses for riders only while it still has a long way to go: shorter ones finish first at full
    // speed, and the riders prefill before its first decode round (FIFO prefill is better for both first tokens)
    generator_.should_yield_prefill = [this](int remaining) -> bool {
      return remaining >= kYieldMinRemaining && has_rider_work();
    };
    generator_.on_prefill_yield = [this](double chunk_sec) { service_riders(chunk_sec, RiderMode::Yield); };
    generator_.on_decode_round = [this]() { service_riders(0.0, RiderMode::Round); };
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
    const int running = (active_ != nullptr) + active_riders();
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
  const int running = (active_ != nullptr) + active_riders();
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
    for (auto& r : riders_)
      if (r.job) r.job->cancel();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  generator_.on_prefill_start = nullptr;
  generator_.on_prefill_chunk = nullptr;
  generator_.is_prefill_cancelled = nullptr;
  generator_.should_yield_prefill = nullptr;
  generator_.on_prefill_yield = nullptr;
  generator_.on_decode_round = nullptr;
}

int Scheduler::active_riders() const {
  int n = 0;
  for (const auto& r : riders_) n += r.job != nullptr;
  return n;
}

bool Scheduler::is_rider_eligible(const Job& job) const {
  if (rider_slots_ <= 0) return false;
  if (job.cancelled() || !job.images.empty() || job.prompt_ids.empty() || !job.resume_prompt_.empty()) return false;
  // a request whose answer outgrows the slot continues as a main job (Job::resume_prompt_), so the output is unchanged
  return std::int64_t(job.prompt_ids.size()) + kRiderReserve <= std::int64_t(rider_ctx_);
}

bool Scheduler::has_rider_work() const {
  if (rider_slots_ <= 0) return false;
  std::lock_guard lock(mutex_);
  if (closed_) return false;
  const int active = active_riders();
  if (active > 0) return true;
  if (active >= rider_slots_) return false;
  for (const auto& j : waiting_)
    if (is_rider_eligible(*j)) return true;
  return false;
}

bool Scheduler::emit_rider(int id, const std::vector<int32_t>& tokens) {
  Rider& r = riders_[std::size_t(id)];
  Job& job = *r.job;
  std::vector<int32_t> out;
  bool done = false;
  for (int32_t tok : tokens) {
    if (job.cancelled()) {
      done = true;
      break;
    }
    out.push_back(tok);
    ++r.emitted;
    if (stop_ids_.contains(tok) || r.emitted >= job.max_new_tokens || job.cancelled()) {
      done = true;
      break;
    }
  }
  if (!out.empty()) {
    if (r.first) {
      r.first = false;
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - job.t_submit);
      counters_.ttft_micros.fetch_add(std::uint64_t(us.count()), std::memory_order_relaxed);
      counters_.ttft_count.fetch_add(1, std::memory_order_relaxed);
    }
    counters_.generation_tokens.fetch_add(out.size(), std::memory_order_relaxed);
    r.out.insert(r.out.end(), out.begin(), out.end());
    job.push(out);
  }
  return done;
}

// Ends rider `id`'s job: `last` is the generator's final result (stats), or null after a cancel or failure.
void Scheduler::finish_rider(int id, const model::ShortStepResult* last) {
  Rider& r = riders_[std::size_t(id)];
  std::shared_ptr<Job> job = r.job;
  constexpr auto rx = std::memory_order_relaxed;
  if (last) {
    job->set_stats(last->stats);
    count_prompt(last->stats);
    counters_.prefill_micros.fetch_add(std::uint64_t(last->stats.prefill_seconds * 1e6), rx);
    counters_.decode_micros.fetch_add(std::uint64_t(last->stats.decode_seconds * 1e6), rx);
    server_log().info("{}: slot=rider{} prefilled={} prefill={:.3f}s decode={:.3f}s rounds={}", job->id, id,
                      last->stats.prompt_tokens, last->stats.prefill_seconds, last->stats.decode_seconds,
                      last->stats.spec_rounds);
  }
  if (job->withdrawn_.load(std::memory_order_acquire)) counters_.cancelled.fetch_add(1, rx);
  else if (last) counters_.completed.fetch_add(1, rx);
  job->finish();
  std::lock_guard lock(mutex_);
  r = Rider{};
}

void Scheduler::fail_rider(int id, const std::string& what) {
  server_log().error("rider {} failed: {}", id, what);
  counters_.failed.fetch_add(1, std::memory_order_relaxed);
  generator_.rider_cancel(id);
  riders_[std::size_t(id)].job->fail("generation failed: " + what);
  finish_rider(id, nullptr);
}

void Scheduler::service_riders(double chunk_sec, RiderMode mode) {
  if (rider_slots_ <= 0) return;
  if (mode == RiderMode::Yield) counters_.short_slot_yields.fetch_add(1, std::memory_order_relaxed);
  const double budget_sec = std::max(0.0, chunk_sec * (double(yield_share_) / 100.0));
  const Clock::time_point t0 = Clock::now();
  auto describe = [](const std::exception& e) { return type_name(e) + ": " + e.what(); };

  for (;;) {
    // ---- admission: the earliest eligible waiting job takes a free rider id (in Drain mode a waiting job
    // becomes the main job instead)
    for (int id = 0; id < rider_slots_; ++id) {
      std::shared_ptr<Job> cand;
      {
        std::lock_guard lock(mutex_);
        if (closed_ || riders_[std::size_t(id)].job) continue;
        if (mode == RiderMode::Drain && !waiting_.empty()) break;
        // the main request shows its first words before riders' prefills take turns with its rounds
        if (mode == RiderMode::Round && main_emitted_ < kMainHeadStart) break;
        auto it = std::find_if(waiting_.begin(), waiting_.end(),
                               [&](const std::shared_ptr<Job>& j) { return is_rider_eligible(*j); });
        if (it == waiting_.end()) break;
        cand = *it;
        waiting_.erase(it);
        riders_[std::size_t(id)].job = cand;  // reserved; released again if the generator says no
      }
      bool ok = false;
      try {
        ok = generator_.rider_begin(id, cand->prompt_ids, cand->max_new_tokens, cand->sampling, stop_list_);
      } catch (const std::exception& e) {
        cand->started();
        fail_rider(id, describe(e));
        continue;
      }
      if (!ok) {  // memory or another rider's prefill: try again before a later round
        std::lock_guard lock(mutex_);
        riders_[std::size_t(id)].job = nullptr;
        waiting_.push_front(cand);
        break;
      }
      cand->started();
      riders_[std::size_t(id)].first = true;
      counters_.short_slot_requests.fetch_add(1, std::memory_order_relaxed);
    }

    bool progress = false;
    for (int id = 0; id < rider_slots_; ++id) {
      Rider& r = riders_[std::size_t(id)];
      if (!r.job) continue;
      // ---- cancel
      if (r.job->cancelled()) {
        generator_.rider_cancel(id);
        finish_rider(id, nullptr);
        progress = true;
        continue;
      }
      // ---- prefill (whole prompt before a main round or while no main job runs; one chunk per yield)
      try {
        while (generator_.rider_prefilling(id)) {
          const model::ShortStepResult step = generator_.rider_prefill(id, mode == RiderMode::Yield ? yield_chunk_ : 1 << 30);
          progress = true;
          if (!step.tokens.empty() && emit_rider(id, step.tokens) && !step.done) {
            generator_.rider_cancel(id);
            finish_rider(id, &step);
            break;
          }
          if (step.done) {
            finish_rider(id, &step);
            break;
          }
          if (mode != RiderMode::Drain) break;  // one chunk per yield or main round: the main keeps streaming
        }
      } catch (const std::exception& e) {
        fail_rider(id, describe(e));
      }
    }

    // ---- decode: one round of every decoding rider (during a main round they ride along in it instead)
    if (mode != RiderMode::Round) {
      try {
        if (generator_.rider_round()) {
          progress = true;
          counters_.rider_rounds.fetch_add(1, std::memory_order_relaxed);
        }
      } catch (const std::exception& e) {
        server_log().error("rider round failed: {}", describe(e));
        for (int id = 0; id < rider_slots_; ++id)
          if (riders_[std::size_t(id)].job) fail_rider(id, describe(e));
      }
    }

    // ---- output
    for (int id = 0; id < rider_slots_; ++id) {
      Rider& r = riders_[std::size_t(id)];
      if (!r.job || generator_.rider_prefilling(id)) continue;
      model::ShortStepResult res;
      try {
        res = generator_.rider_take(id);
      } catch (const std::exception& e) {
        fail_rider(id, describe(e));
        continue;
      }
      const bool stopped = emit_rider(id, res.tokens);
      if (res.done && res.clipped && !stopped && !r.job->cancelled()) {
        // the slot filled up: the request continues as the next main job from where it stopped
        std::shared_ptr<Job> job = r.job;
        job->resume_prompt_ = job->prompt_ids;
        job->resume_prompt_.insert(job->resume_prompt_.end(), r.out.begin(), r.out.end());
        job->resume_done_ = r.emitted;
        counters_.short_slot_resumed.fetch_add(1, std::memory_order_relaxed);
        server_log().info("{}: rider slot full after {} tokens; continuing as a main job", job->id, r.emitted);
        std::lock_guard lock(mutex_);
        r = Rider{};
        waiting_.push_front(job);
        continue;
      }
      if (stopped && !res.done) generator_.rider_cancel(id);
      if (stopped || res.done) finish_rider(id, &res);
    }

    if (mode == RiderMode::Round) break;
    if (mode == RiderMode::Yield) {
      if (std::chrono::duration<double>(Clock::now() - t0).count() >= budget_sec || !progress) break;
      continue;
    }
    // Drain: until no rider is left or a main job waits
    std::lock_guard lock(mutex_);
    if (closed_ || active_riders() == 0 || !waiting_.empty() || !progress) break;
  }
  cv_.notify_all();
}

void Scheduler::loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mutex_);
      // idle: let the generator use the time (bounded batches), then sleep until work arrives
      while (waiting_.empty() && active_riders() == 0 && !closed_) {
        lock.unlock();
        const bool more = generator_.idle_work();
        lock.lock();
        if (!more) break;
      }
      cv_.wait(lock, [&] { return !waiting_.empty() || active_riders() > 0 || closed_; });
      if (closed_) {
        for (int id = 0; id < rider_slots_; ++id) {
          if (!riders_[std::size_t(id)].job) continue;
          lock.unlock();
          generator_.rider_cancel(id);
          finish_rider(id, nullptr);
          lock.lock();
        }
        return;
      }
      if (!waiting_.empty()) {
        job = active_ = waiting_.front();
        waiting_.pop_front();
      }
    }
    if (!job) {  // riders only: decode them together until a main job arrives or they end
      service_riders(0.0, RiderMode::Drain);
      continue;
    }
    run(*job);
    if (job->withdrawn_.load(std::memory_order_acquire))
      counters_.cancelled.fetch_add(1, std::memory_order_relaxed);
    job->finish();
    std::lock_guard lock(mutex_);
    active_ = nullptr;
  }
}

void Scheduler::run(Job& job) {
  if (job.cancelled()) return;
  const bool resumed = !job.resume_prompt_.empty();
  if (!resumed) job.started();
  int n = job.resume_done_;
  bool first = !resumed;
  main_emitted_ = 0;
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
      ++main_emitted_;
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
    model::Sampling sampling = job.sampling;
    if (resumed && !sampling.forced.empty())
      sampling.forced = sampling.forced.subspan(std::min(sampling.forced.size(), std::size_t(job.resume_done_)));
    const model::GenerateStats st =
        resumed ? generator_.generate(model::Prompt{job.resume_prompt_, {}}, job.max_new_tokens - job.resume_done_,
                                      sampling, stop_list_, on_tokens)
                : generator_.generate(model::Prompt{job.prompt_ids, job.images}, job.max_new_tokens, job.sampling,
                                      stop_list_, on_tokens);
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
      std::array<double, 9> width_ms{};
      for (const auto& round : st.spec_trace) {
        verify_ms += round.verify_ms;
        draft_ms += round.draft_ms;
        if (round.width > 0 && round.width < int(widths.size())) ++widths[round.width], width_ms[round.width] += round.verify_ms;
      }
      std::string per;
      for (int w = 1; w < int(widths.size()); ++w)
        if (widths[w]) per += fmt::format(" w{}={}x{:.2f}ms", w, widths[w], width_ms[w] / widths[w]);
      server_log().info("{}: spec_profile rounds={} verify_total_ms={:.3f} draft_total_ms={:.3f}{}", job.id,
                        st.spec_trace.size(), verify_ms, draft_ms, per);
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
