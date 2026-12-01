// StreamParser goldens: per-token Delta sequences, finished flags, finish(), Completion and merge_deltas.
#include "text/chat.h"
#include "text_test.h"

using namespace ingine::text;
using Json = nlohmann::ordered_json;

namespace {

Json to_json(const Delta& d) {
  Json j = Json::object();
  j["reasoning_content"] = d.reasoning_content;
  j["content"] = d.content;
  if (d.tool_call) {
    Json tc = Json::object();
    tc["index"] = d.tool_call->index;
    tc["id"] = d.tool_call->id ? Json(*d.tool_call->id) : Json(nullptr);
    tc["name"] = d.tool_call->name ? Json(*d.tool_call->name) : Json(nullptr);
    tc["arguments"] = d.tool_call->arguments;
    j["tool_call"] = std::move(tc);
  } else {
    j["tool_call"] = nullptr;
  }
  return j;
}

Json to_json(const std::vector<Delta>& ds) {
  Json j = Json::array();
  for (const Delta& d : ds) j.push_back(to_json(d));
  return j;
}

}  // namespace

int main() {
  const auto dir = test::model_dir();
  if (dir.empty()) return test::kSkip;
  const Json golden = test::load_golden("stream.json");
  const ChatFormat fmt = ChatFormat::load(dir);
  test::Checker c;
  for (const Json& cs : golden) {
    const std::string note = cs["note"].get<std::string>();
    std::vector<std::string> stop;
    if (cs["stop"].is_array()) stop = cs["stop"].get<std::vector<std::string>>();
    int counter = 0;
    const auto prefill = cs["prefill"].get<std::vector<int32_t>>();
    StreamParser p = fmt.parser(prefill, stop, [&counter] { return "call_" + std::to_string(counter++); });
    std::vector<Delta> all;
    const auto tokens = cs["tokens"].get<std::vector<int32_t>>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto ds = p.feed(tokens[i]);
      all.insert(all.end(), ds.begin(), ds.end());
      const Json& step = cs["steps"][i];
      const Json got = to_json(ds);
      c.expect(got == step["deltas"], note + ": step " + std::to_string(i) + "\n  got  " + got.dump() + "\n  want " +
                                          step["deltas"].dump());
      c.expect(p.finished() == step["finished"].get<bool>(), note + ": finished at step " + std::to_string(i));
    }
    const auto fin = p.finish();
    all.insert(all.end(), fin.begin(), fin.end());
    c.expect(to_json(fin) == cs["finish"], note + ": finish\n  got  " + to_json(fin).dump() + "\n  want " +
                                               cs["finish"].dump());
    c.expect(to_json(p.finish()) == cs["finish_again"], note + ": finish again");
    c.expect(p.num_tokens() == cs["num_tokens"].get<int>(), note + ": num_tokens");
    c.expect(p.finished() == cs["finished"].get<bool>(), note + ": finished");
    const Completion r = p.result();
    const Json& want = cs["result"];
    c.expect(r.reasoning_content == want["reasoning_content"].get<std::string>(), note + ": reasoning_content");
    c.expect(r.content == want["content"].get<std::string>(),
             note + ": content got " + test::show(r.content) + " want " + want["content"].dump());
    Json calls = Json::array();
    for (const ToolCall& tc : r.tool_calls) calls.push_back(Json{{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
    c.expect(calls == want["tool_calls"], note + ": tool_calls\n  got  " + calls.dump() + "\n  want " +
                                              want["tool_calls"].dump());
    c.expect(r.finish_reason == (want["finish_reason"].is_null() ? std::nullopt
                                                                  : std::optional(want["finish_reason"].get<std::string>())),
             note + ": finish_reason " + r.finish_reason.value_or("null"));
    c.expect(p.finish_reason() == r.finish_reason, note + ": finish_reason accessor");
    c.expect(to_json(merge_deltas(all)) == cs["merged"], note + ": merge_deltas");

    // Non-streaming parse stops at the first finished state and must agree with the stream.
    counter = 0;
    const Completion np = fmt.parse(tokens, prefill, stop, [&counter] { return "call_" + std::to_string(counter++); });
    c.expect(np.content == r.content && np.reasoning_content == r.reasoning_content && np.tool_calls == r.tool_calls &&
                 np.finish_reason == r.finish_reason && !np.error.has_value(),
             note + ": parse() agrees with the stream");
  }

  // Ingine #6: entering <|content_thinking|> under forbid_thinking=true fails closed immediately.
  {
    const auto prefill = fmt.no_thinking_prefill();
    const auto tokens = fmt.tokenizer().encode(
        "{\"a\":1}<|end_message|><|message_model|><|content_thinking|>second thoughts<|end_message|>"
        "<|message_model|><|content_text|>{\"a\":2}<|end_message|><|content_model_end_sampling|>",
        true);
    StreamParser p = fmt.parser(prefill, {}, {}, true);
    std::string streamed_content, streamed_reasoning;
    int fed = 0;
    for (int32_t tok : tokens) {
      if (p.finished()) break;
      ++fed;
      for (const Delta& d : p.feed(tok)) {
        streamed_content += d.content;
        streamed_reasoning += d.reasoning_content;
      }
    }
    const auto fin = p.finish();
    c.expect(fin.empty(), "forbid_thinking: finish() emits no trailing deltas");
    c.expect(p.finished(), "forbid_thinking: finished immediately on thinking token");
    c.expect(p.error().has_value(), "forbid_thinking: error() is populated");
    c.expect(!p.finish_reason().has_value(), "forbid_thinking: finish_reason is unset on error");
    c.expect(fed < static_cast<int>(tokens.size()), "forbid_thinking: stopped before second text block");
    c.expect(streamed_content == "{\"a\":1}", "forbid_thinking: only pre-violation text streamed");
    c.expect(streamed_reasoning.empty(), "forbid_thinking: zero reasoning deltas streamed");
    const Completion r = p.result();
    const Completion np = fmt.parse(tokens, prefill, {}, {}, true);
    c.expect(np.content == r.content && np.reasoning_content.empty() && !np.finish_reason.has_value() &&
                 np.error == r.error,
             "forbid_thinking: parse() agrees with streaming");

    const Completion allowed = fmt.parse(tokens, prefill, {}, {}, false);
    c.expect(!allowed.error.has_value() && allowed.finish_reason == "stop", "forbid_thinking=false: normal stop");
    c.expect(allowed.reasoning_content == "second thoughts", "forbid_thinking=false: reasoning preserved");
    c.expect(allowed.content == "{\"a\":1}{\"a\":2}", "forbid_thinking=false: existing concatenation preserved");
  }

  // Mia 0050: rescue stray tool-call blocks when no tools are declared; preserve strict parsing when false.
  {
    const auto tokens1 = fmt.tokenizer().encode(
        "<|message_model|><|content_text|>I'll check.<|end_message|>"
        "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls /tmp\"}}"
        "<|end_message|><|content_model_end_sampling|>",
        true);
    const Completion rescued = fmt.parse(tokens1, {}, {}, {}, false, true);
    c.expect(rescued.tool_calls.empty() && rescued.finish_reason == "stop", "stray tool call: no tool_calls emitted");
    c.expect(rescued.content == "I'll check.\n\n```bash\nls /tmp\n```\n",
             "stray tool call: fenced bash block rescued, got " + test::show(rescued.content));
    const Completion strict = fmt.parse(tokens1, {}, {}, {}, false, false);
    c.expect(strict.tool_calls.size() == 1 && strict.tool_calls[0].name == "bash" &&
                 strict.finish_reason == "tool_calls",
             "stray tool call disabled: strict tool call preserved");

    const auto tokens2 = fmt.tokenizer().encode(
        "<|message_model|><|content_text|>Exploring.<|end_message|>"
        "<|message_model|>apis.a.b(x=1)<|end_message|><|content_model_end_sampling|>",
        true);
    const Completion hdr = fmt.parse(tokens2, {}, {}, {}, false, true);
    c.expect(hdr.tool_calls.empty() && hdr.finish_reason == "stop", "stray header: stop reason");
    c.expect(hdr.content == "Exploring.\n\n```python\nprint(apis.a.b(x=1))\n```\n",
             "stray header: bare python call rescued, got " + test::show(hdr.content));
  }
  return c.finish("text_stream");
}
