#!/usr/bin/env python3
"""TWinkling v4 prefix/parking bench (stdlib, runs next to the server). pbench.py PORT TEST [LABEL]
TESTS: shared4 (4 concurrent chats sharing a ~12K system prompt), serial (6 sequential subagents sharing it),
alternate (two 30K conversations alternating turns), parity (greedy answers with a restored prefix vs cold)."""
import json, sys, time, uuid, random, threading, urllib.request, concurrent.futures as cf
PORT, TEST = int(sys.argv[1]), sys.argv[2]
LABEL = sys.argv[3] if len(sys.argv) > 3 else TEST
BASE = f"http://127.0.0.1:{PORT}"
rnd = random.Random(7)
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split()

def tools_block(n_tools, seed):
    r = random.Random(seed)
    out = ["You are a coding agent. Use the tools below. Follow the rules exactly.\n"]
    for i in range(n_tools):
        args = ", ".join(f'"{r.choice(WORDS)}_{j}": {{"type": "string", "description": "{" ".join(r.choice(WORDS) for _ in range(12))}"}}' for j in range(6))
        out.append(f'## tool_{i}\n{{"name": "tool_{i}", "description": "{" ".join(r.choice(WORDS) for _ in range(40))}", "parameters": {{{args}}}}}\n')
    return "".join(out)

def filler(words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) + str(r.randint(0, 999)) for _ in range(words))

SYSTEM = tools_block(60, 1)  # about 12K tokens

def chat(messages, max_tokens=64, temperature=0):
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "reasoning_effort": "none", "enable_thinking": False, "stream": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                for c in d.get("choices") or []:
                    t = (c.get("delta") or {}).get("content")
                    if t:
                        if first is None: first = time.time()
                        text.append(t)
    return {"ttft": round((first or time.time()) - t0, 3), "wall": round(time.time() - t0, 3), "text": "".join(text)}

def metrics():
    out = {}
    for line in urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode().splitlines():
        if line and not line.startswith("#"):
            k, v = line.rsplit(" ", 1); out[k] = float(v)
    return out

def task(i, words=3000, fixed=False):
    tid = f"{i:08x}" if fixed else uuid.uuid4().hex[:8]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Task {tid}. Context: {filler(words, 100 + i)}\nReply with the word DONE and the task id."}]

res = {"label": LABEL, "test": TEST}
chat([{"role": "user", "content": "warm up"}], 4)
m0 = metrics(); t0 = time.time()
if TEST == "shared4":
    # a first chat primes nothing: the four start together on an empty cache
    with cf.ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda i: chat(task(i, 6000), 128, 1.0), range(4)))
    res["ttft"] = sorted(r["ttft"] for r in rows); res["wall"] = max(r["wall"] for r in rows)
    with cf.ThreadPoolExecutor(4) as ex:  # a second wave: the shared prefix is known now
        rows = list(ex.map(lambda i: chat(task(10 + i, 6000), 128, 1.0), range(4)))
    res["ttft_wave2"] = sorted(r["ttft"] for r in rows); res["wall_wave2"] = max(r["wall"] for r in rows)
elif TEST == "serial":
    rows = [chat(task(i, 3000), 32, 1.0) for i in range(6)]
    res["ttft"] = [r["ttft"] for r in rows]
elif TEST == "alternate":
    convs = [[{"role": "system", "content": tools_block(40, 50 + k)}, {"role": "user", "content": filler(16000, 200 + k) + "\nSummarise in one line."}] for k in range(2)]
    ttfts = []
    for turn in range(3):
        for k in range(2):
            r = chat(convs[k], 48, 1.0); ttfts.append(r["ttft"])
            convs[k] = convs[k] + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": f"Turn {turn}: one more line please."}]
    res["ttft"] = ttfts
elif TEST == "vision":
    import base64, struct, zlib
    def png(w, h, px):
        raw = b"".join(b"\x00" + b"".join(bytes(px(x, y)) for x in range(w)) for y in range(h))
        ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")
    imgs = {"red|blue": png(320, 240, lambda x, y: (220, 20, 20) if x < 160 else (20, 40, 220)),
            "green": png(200, 200, lambda x, y: (20, 200, 40))}
    rows = []
    for name in ["red|blue", "green", "red|blue"]:
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(imgs[name]).decode()}},
                {"type": "text", "text": "Name the colour of the left half and of the right half of this image, two words, nothing else."}]}]
        r = chat(msg, 16, 0); rows.append({"image": name, "answer": r["text"].strip(), "ttft": r["ttft"]})
    res["vision"] = rows
    m = metrics(); res["images_encoded"] = m.get("ingine_images_encoded_total"); res["image_cache_hits"] = m.get("ingine_image_cache_hits_total")
elif TEST == "parity":
    # same prompts, greedy: the first run fills the cache, the second run restores the shared prefix
    outs = []
    for rep in range(2):
        outs.append([chat(task(500 + i, 2500, fixed=True) + [{"role": "assistant", "content": "DONE"}, {"role": "user", "content": "Now list five of the tool names above with one line each on what they do."}], 160, 0)["text"] for i in range(3)])
    res["identical"] = [a == b for a, b in zip(outs[0], outs[1])]
    res["texts"] = outs[0] + outs[1]
m1 = metrics()
d = lambda k: m1.get(k, 0) - m0.get(k, 0)
res["prefill_tokens"] = d("ingine_prefill_tokens_total"); res["cached_tokens"] = d("ingine_prompt_tokens_cached_total")
res["wall_total"] = round(time.time() - t0, 2)
print("RESULT " + json.dumps(res), flush=True)
