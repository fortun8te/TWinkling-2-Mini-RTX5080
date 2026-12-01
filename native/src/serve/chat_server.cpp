#include "serve/chat_server.h"

#include "engine/log.h"
#include "serve/http_transport.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ingine::serve {
namespace {

using engine::Clock;

constexpr auto kPollInterval = std::chrono::milliseconds(50);  // between client-disconnect checks

// self.path.split("?", 1)[0].rstrip("/")
std::string route_path(const httplib::Request& req) {
  std::string path = req.target.substr(0, req.target.find('?'));
  while (!path.empty() && path.back() == '/') path.pop_back();
  return path;
}

void send_json(httplib::Response& res, int status, const Json& body) {
  res.status = status;
  res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
  send_json(res, status, error_body(status, message, param));
}

std::string sse(std::string_view payload) {
  std::string out;
  out.reserve(payload.size() + 8);
  out.append("data: ").append(payload).append("\n\n");
  return out;
}

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

// One request's state on its request thread.
struct Exchange {
  Exchange(std::shared_ptr<engine::Job> job_, text::StreamParser parser_, ChatRequest req_)
      : job(std::move(job_)), parser(std::move(parser_)), req(std::move(req_)), created(std::time(nullptr)) {}

  std::shared_ptr<engine::Job> job;
  text::StreamParser parser;
  ChatRequest req;
  int64_t created;
  std::optional<std::string> failure;
  std::optional<Clock::time_point> t_first;
};

// Drains the job's output into the parser until it reports a finish reason; `gone()` is polled every
// kPollInterval and ends the exchange with ClientDisconnected. `emit` receives every batch's deltas.
void pump(Exchange& x, const std::function<bool()>& gone, const std::function<void(std::vector<text::Delta>&)>& emit) {
  Clock::time_point last_check = Clock::now();
  for (;;) {
    engine::JobBatch batch = x.job->take(kPollInterval);
    const Clock::time_point now = Clock::now();
    if (now - last_check >= kPollInterval) {
      last_check = now;
      if (gone()) throw ClientDisconnected();
    }
    if (batch.empty()) continue;
    std::vector<text::Delta> deltas;
    for (int32_t tok : batch.tokens) {
      if (x.parser.finished()) continue;
      if (!x.t_first) x.t_first = Clock::now();
      std::vector<text::Delta> d = x.parser.feed(tok);
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
      if (x.parser.finished()) x.job->cancel();  // stop string / stop token: nothing more to generate
    }
    if (batch.failure) x.failure = std::move(batch.failure);
    if (x.parser.error() && !x.failure) x.failure = x.parser.error();
    if (x.parser.finished() || batch.end) {
      std::vector<text::Delta> d = x.parser.finish();
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
    }
    if (!deltas.empty()) emit(deltas);
    if (x.parser.finish_reason() || x.parser.error()) break;
  }
}

Json usage(const Exchange& x) {
  const int prompt = int(x.job->prompt_ids.size());
  const int completion = x.parser.num_tokens();
  return Json{{"prompt_tokens", prompt}, {"completion_tokens", completion}, {"total_tokens", prompt + completion}};
}

bool stray_rescue_enabled() {
  const char* v = std::getenv("INGINE_STRAY_TOOL_RESCUE");
  return !(v && std::string_view(v) == "0");
}

void log_done(const Exchange& x) {
  const Clock::time_point now = Clock::now();
  const engine::Job& job = *x.job;
  const double queued = seconds(job.t_start().value_or(now) - job.t_submit);
  const int n = x.parser.num_tokens();
  const double decode_wall = x.t_first ? seconds(now - *x.t_first) : 0.0;
  const std::string rate =
      x.t_first && n > 1 ? fmt::format("{:.1f} tok/s", (n - 1) / std::max(decode_wall, 1e-9)) : "-";
  const std::string ttft = x.t_first ? fmt::format("{:.3f}s", seconds(*x.t_first - job.t_submit)) : "-";
  const auto& finish = x.parser.finish_reason();
  const auto st = job.stats();
  std::string timing_split;
  if (st) {
    timing_split = fmt::format(" reuse={} reused={} prefilled={} prefill={:.3f}s vit={:.3f}s decode_s={:.3f}s",
                               model::to_string(st->reuse), st->reused_tokens,
                               std::max(0, st->prompt_tokens - st->reused_tokens), st->prefill_seconds,
                               st->vision_seconds, st->decode_seconds);
  }
  const std::string rescued =
      x.parser.stray_rescued() > 0 ? fmt::format(" stray_rescued={}", x.parser.stray_rescued()) : std::string();
  engine::server_log().info("{}: prompt={} completion={} finish={} queued={:.3f}s ttft={} decode={}{}{}{}", job.id,
                            job.prompt_ids.size(), n, finish ? *finish : std::string("None"), queued, ttft, rate,
                            timing_split, rescued, x.failure ? " error=" + *x.failure : std::string());
}

void log_disconnected(const Exchange& x) {
  engine::server_log().info("{}: client disconnected after {} tokens; cancelled", x.job->id, x.parser.num_tokens());
}

Json chunk(const Exchange& x, const std::string& model_id, Json delta, const std::optional<std::string>& finish) {
  Json c{{"id", x.job->id},
         {"object", "chat.completion.chunk"},
         {"created", x.created},
         {"model", model_id},
         {"system_fingerprint", nullptr},
         {"choices", Json::array({Json{{"index", 0},
                                       {"delta", std::move(delta)},
                                       {"logprobs", nullptr},
                                       {"finish_reason", finish ? Json(*finish) : Json()}}})}};
  if (x.req.include_usage) c["usage"] = nullptr;
  return c;
}

struct StreamState {
  explicit StreamState(std::shared_ptr<Exchange> x_) : x(std::move(x_)) {}
  std::shared_ptr<Exchange> x;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> started{false};
};

}  // namespace

ChatServer::ChatServer(model::Generator& generator, const text::ChatFormat& fmt, ServerOptions options)
    : fmt_(fmt),
      model_id_(options.model_id.empty() ? generator.model_id() : options.model_id),
      max_model_len_(options.max_model_len ? options.max_model_len : generator.max_model_len()),
      spec_draft_window_(generator.spec_draft_window()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
        ImageOptions images = options.images;
        images.enabled = images.enabled && generator.supports_images();
        return images;
      }()),
      created_(std::time(nullptr)),
      scheduler_(generator, fmt.stop_ids(), options.max_queue) {
  // A pool thread per connection, as ThreadingHTTPServer: the running request, the waiting ones, the ones
  // rejected with 503 and /health probes must all be served concurrently.
  server_.new_task_queue = [] { return new httplib::ThreadPool(8, 1024); };
  server_.set_socket_options(configure_http_server_socket);
  register_routes();
}

ChatServer::~ChatServer() { stop(); }

void ChatServer::register_routes() {
  server_.set_logger([](const httplib::Request& req, const httplib::Response& res) {
    engine::server_log().debug("{} \"{} {} {}\" {} -", req.remote_addr, req.method, req.target, req.version,
                               res.status);
  });
  server_.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_get(req, res); });
  server_.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_post(req, res); });
}

// Prometheus text exposition. The names follow NInfer's /metrics (ninfer_ -> ingine_) so that dashboards that
// read one can read the other.
std::string ChatServer::metrics_text() const {
  const engine::SchedulerCounters& c = scheduler_.counters();
  const engine::SchedulerStats st = scheduler_.stats();
  constexpr auto r = std::memory_order_relaxed;
  const auto v = [&](const std::atomic<std::uint64_t>& a) { return a.load(r); };
  const auto secs = [&](const std::atomic<std::uint64_t>& a) { return double(a.load(r)) / 1e6; };
  std::string label;
  for (char ch : model_id_) {
    if (ch == '\\' || ch == '"') label.push_back('\\');
    if (ch == '\n') {
      label += "\\n";
      continue;
    }
    label.push_back(ch);
  }
  const std::uint64_t prompt = v(c.prompt_tokens), reused = v(c.reused_tokens);
  std::string o;
  const auto gauge = [&](const char* name, const char* help, const std::string& value) {
    o += fmt::format("# HELP ingine_{0} {1}\n# TYPE ingine_{0} gauge\ningine_{0} {2}\n", name, help, value);
  };
  const auto counter = [&](const char* name, const char* help, const std::string& value) {
    o += fmt::format("# HELP ingine_{0} {1}\n# TYPE ingine_{0} counter\ningine_{0} {2}\n", name, help, value);
  };
  o += "# HELP ingine_model_info Served model.\n# TYPE ingine_model_info gauge\n";
  o += fmt::format("ingine_model_info{{model_name=\"{}\",speculative_backend=\"{}\"}} 1\n", label,
                   spec_draft_window_ > 0 ? "dspark" : "none");
  gauge("max_context_tokens", "Context limit (max_model_len).", std::to_string(max_model_len_));
  gauge("requests_running", "Requests generating now.", std::to_string(st.running_count));
  gauge("requests_waiting", "Requests waiting behind the running one.", std::to_string(st.waiting));
  o += "# HELP ingine_requests_total Requests by outcome.\n# TYPE ingine_requests_total counter\n";
  o += fmt::format("ingine_requests_total{{outcome=\"completed\"}} {}\n", v(c.completed));
  o += fmt::format("ingine_requests_total{{outcome=\"cancelled\"}} {}\n", v(c.cancelled));
  o += fmt::format("ingine_requests_total{{outcome=\"failed\"}} {}\n", v(c.failed));
  o += fmt::format("ingine_requests_total{{outcome=\"rejected\"}} {}\n", v(c.rejected));
  counter("prompt_tokens_total", "Prompt tokens (counted when the prefill starts).", std::to_string(prompt));
  counter("prompt_tokens_cached_total", "Prompt tokens taken from the reused prefix.", std::to_string(reused));
  counter("prefill_tokens_total", "Prompt tokens prefilled (live, per chunk run on the GPU).",
          std::to_string(v(c.prefilled_tokens)));
  counter("generation_tokens_total", "Generated tokens (live).", std::to_string(v(c.generation_tokens)));
  counter("prefill_seconds_total", "Prefill time of ended requests.", fmt::format("{:.6f}", secs(c.prefill_micros)));
  counter("decode_seconds_total", "Decode time of ended requests.", fmt::format("{:.6f}", secs(c.decode_micros)));
  o += "# HELP ingine_time_to_first_token_seconds Submit to first token.\n"
       "# TYPE ingine_time_to_first_token_seconds summary\n";
  o += fmt::format("ingine_time_to_first_token_seconds_sum {:.6f}\n", secs(c.ttft_micros));
  o += fmt::format("ingine_time_to_first_token_seconds_count {}\n", v(c.ttft_count));
  gauge("spec_decode_draft_window", "Drafts a speculative round verifies at most.", std::to_string(spec_draft_window_));
  counter("spec_decode_rounds_total", "Speculative rounds of ended requests.", std::to_string(v(c.spec_rounds)));
  counter("spec_decode_draft_tokens_total", "Drafts verified.", std::to_string(v(c.spec_drafted)));
  counter("spec_decode_accepted_tokens_total", "Drafts accepted.", std::to_string(v(c.spec_accepted)));
  counter("image_tokens_total", "Image tokens in prompts of ended requests.", std::to_string(v(c.image_tokens)));
  counter("images_encoded_total", "Images run through the vision tower.", std::to_string(v(c.images_encoded)));
  counter("image_cache_hits_total", "Images served from the host embedding LRU cache.",
          std::to_string(v(c.image_cache_hits)));
  counter("short_slot_yields_total", "Long-prefill chunk boundaries yielded to the short slot.",
          std::to_string(v(c.short_slot_yields)));
  counter("short_slot_requests_total", "Short requests served concurrently on the bounded short slot.",
          std::to_string(v(c.short_slot_requests)));
  return o;
}

Json ChatServer::model_card() const {
  return Json{{"id", model_id_},
              {"object", "model"},
              {"created", created_},
              {"owned_by", "ingine"},
              {"max_model_len", max_model_len_},
              {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})}};
}

void ChatServer::handle_get(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path == "/health") {
    const engine::SchedulerStats st = scheduler_.stats();
    send_json(res, 200,
              Json{{"status", "ok"},
                   {"model", model_id_},
                   {"waiting", st.waiting},
                   {"running", st.running},
                   {"max_queue", st.max_queue}});
  } else if (path == "/metrics") {
    res.status = 200;
    res.set_content(metrics_text(), "text/plain; version=0.0.4; charset=utf-8");
  } else if (path == "/v1/models") {
    send_json(res, 200, Json{{"object", "list"}, {"data", Json::array({model_card()})}});
  } else if (path == "/v1/models/" + model_id_) {
    send_json(res, 200, model_card());
  } else {
    send_error(res, 404, "no route for GET " + path);
  }
}

void ChatServer::handle_post(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path != "/v1/chat/completions") {
    send_error(res, 404, "no route for POST " + path);
    return;
  }
  if (!req.has_header("Content-Length")) {
    res.set_header("Connection", "close");
    send_error(res, 411, "Content-Length required");
    return;
  }
  ChatRequest request;
  try {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::parse_error& e) {
      send_error(res, 400, std::string("invalid JSON body: ") + e.what());
      return;
    }
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    request = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_);
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
    return;
  } catch (const text::ChatError& e) {
    send_error(res, 400, e.what(), e.param);
    return;
  }
  complete(req, res, std::move(request));
}

void ChatServer::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request) {
  auto job = std::make_shared<engine::Job>(request.prompt_ids, request.max_new_tokens, request.sampling,
                                           std::move(request.images));
  if (!scheduler_.submit(job)) {
    res.set_header("Retry-After", "1");
    send_error(res, 503, "server busy: request queue is full");
    return;
  }
  const bool rescue_stray = !request.tools_declared && stray_rescue_enabled();
  text::StreamParser parser = fmt_.parser(request.prefill_ids, request.stop, {}, request.forbid_thinking, rescue_stray);
  auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), std::move(request));

  if (!x->req.stream) {
    try {
      pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
    } catch (const ClientDisconnected&) {
      scheduler_.withdraw(x->job);
      log_disconnected(*x);
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    log_done(*x);
    if (x->failure) {
      send_error(res, 500, *x->failure);
      return;
    }
    const text::Completion result = x->parser.result();
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
      Json calls = Json::array();
      for (const text::ToolCall& tc : result.tool_calls) {
        calls.push_back(Json{{"id", tc.id},
                             {"type", "function"},
                             {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      message["tool_calls"] = std::move(calls);
    }
    send_json(res, 200,
              Json{{"id", x->job->id},
                   {"object", "chat.completion"},
                   {"created", x->created},
                   {"model", model_id_},
                   {"system_fingerprint", nullptr},
                   {"choices", Json::array({Json{{"index", 0},
                                                 {"message", std::move(message)},
                                                 {"logprobs", nullptr},
                                                 {"finish_reason", result.finish_reason ? Json(*result.finish_reason)
                                                                                        : Json()}}})},
                   {"usage", usage(*x)}});
    return;
  }

  auto state = std::make_shared<StreamState>(std::move(x));
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, state](size_t, httplib::DataSink& sink) -> bool {
        if (state->started.exchange(true, std::memory_order_acq_rel)) {
          sink.done();
          return true;
        }
        Exchange& x = *state->x;
        SseTransport transport(sink, state->cancelled);
        try {
          transport.write(sse(dump(chunk(x, model_id_, Json{{"role", "assistant"}, {"content", ""}}, std::nullopt))));
          pump(x, [&] { return transport.poll(); },
               [&](std::vector<text::Delta>& deltas) {
                 for (const text::Delta& d : text::merge_deltas(deltas)) {
                   transport.write(sse(dump(chunk(x, model_id_, delta_json(d), std::nullopt))));
                 }
               });
        } catch (const ClientDisconnected&) {
          scheduler_.withdraw(x.job);
          log_disconnected(x);
          return false;
        }
        log_done(x);
        try {
          if (x.failure) {
            transport.write(sse(dump(error_body(500, *x.failure))));
          } else {
            transport.write(sse(dump(chunk(x, model_id_, Json::object(), x.parser.finish_reason()))));
            if (x.req.include_usage) {
              transport.write(sse(dump(Json{{"id", x.job->id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", x.created},
                                            {"model", model_id_},
                                            {"system_fingerprint", nullptr},
                                            {"choices", Json::array()},
                                            {"usage", usage(x)}})));
            }
          }
          transport.write(sse("[DONE]"));
        } catch (const ClientDisconnected&) {
          return false;
        }
        sink.done();
        return true;
      },
      [this, state](bool success) {
        // The client left before or while streaming: the job must not keep (or start) generating.
        if (!success || !state->started.load(std::memory_order_acquire)) scheduler_.withdraw(state->x->job);
      });
}

bool ChatServer::bind(const std::string& host, int port) {
  if (port == 0) {
    port_ = server_.bind_to_any_port(host);
    return port_ > 0;
  }
  port_ = port;
  return server_.bind_to_port(host, port);
}

bool ChatServer::listen() { return server_.listen_after_bind(); }

void ChatServer::start() {
  thread_ = std::thread([this] { server_.listen_after_bind(); });
  server_.wait_until_ready();
}

void ChatServer::stop() {
  scheduler_.close();
  server_.stop();
  if (thread_.joinable()) thread_.join();
}

}  // namespace ingine::serve
