# TWinkling · Inkling 2 Mini on one RTX 5080

**A C++/CUDA inference engine that runs Inkling 2 Mini with 256K context on a single 16 GB GeForce RTX 5080, at 250 W, with the official weights.**

TWinkling is a fork of [ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine), the custom engine built for one RTX 5090. The 5090 keeps the whole model in 32 GB. The 5080 has half that, so TWinkling was rebuilt around the smaller card: experts split between VRAM and pinned host RAM, a prefill path that streams the rest over PCIe while it computes, 4-bit KV cache for long context, and Blackwell SM120 kernels tuned for the 5080's 84 SMs and 12-SM GPCs.

![TWinkling: Inkling 2 Mini on one RTX 5080](benchmarks/rtx5080/long-context/cover.png)

## v4 (1 Dec 2026)

Release `8df9eaf` was verified on one RTX 5080 at 250 W in Quiet mode with 256K context, on-demand vision, four batch slots and an 8 GiB prefix cache.

| Workload | v4 | Phase 3 comparison |
| --- | ---: | --- |
| Single-chat decode, median | **181.7 tok/s** | 137.7 tok/s (+32%) |
| Four-way batched decode | **251.9 tok/s aggregate** | |
| Four-way max time to first token | **548 ms** | |
| Cold prefill, 15.6K prompt | **10,675 tok/s** | +48% |

Separate v4 benchmark peaks reached 257.4 tok/s for one chat, 280.0 tok/s aggregate for four chats and 1.64 generated tok/J.

![Phase 3 and v4 single-chat decode medians and v4 four-chat aggregate](benchmarks/rtx5080/v4-decode.png)

- `--prefix-cache-mb 8192` stores shared-prefix snapshots in host RAM. For a 15.6K prompt, a warm hit cut time to first token from 1,464 ms to 498 ms (2.9× faster). The parity check took 7.41 s with caching, down from 18.99 s (2.56× faster), with 3/3 bit-identical outputs.
- The on-demand vision tower keeps 610 MiB of weights in host RAM and maps the GPU range during encoding. Image encoding took 360 ms cold and 174 ms on repeat. Between encodes, the freed VRAM held 596 additional tiered experts and 138 lent experts in the verified run.
- 8 MiB `TieredBuffer` chunks and single-call tail access cut WSL2 expert tier promotion from 1.08 s to 0.37 s and range setup from 4.00 s to 3.12 s.

![v4 time to first token on a 15.6K prompt, cold and with a warm shared prefix](benchmarks/rtx5080/v4-prefix.png)

[Recorded measurements](benchmarks/rtx5080/measurements.json). Regenerate the PNGs with `python3 benchmarks/rtx5080/plot.py`.

## Phase 3 long-context results

![Start of tuning vs Phase 3 on the RTX 5080: decode up to 2.4x, first token up to 3.7x faster, load 2.8x faster](benchmarks/rtx5080/long-context/summary.svg)

| RTX 5080 · 250 W | Start | Phase 3 | Change |
| --- | ---: | ---: | ---: |
| Decode, 16K prompt | 139 tok/s | **294 tok/s** | **+112%** |
| Decode, 128K prompt | 85 tok/s | **208 tok/s** | **+145%** |
| Decode, 256K prompt | 57 tok/s | **141 tok/s** | **+147%** |
| First token, 16K | 4.3 s | **1.43 s** | **−67%** |
| First token, 128K | 75.3 s | **19.9 s** | **−74%** |
| First token, 256K | 182.5 s | **60.7 s** | **−67%** |
| Load to ready | 12.3 s | **3.9 s** | **−68%** |

Same fixtures, seeds and flags in every column. Decode is streamed tok/s on a real coding task with the prompt already in context (recall reaches 315 / 193 / 123 tok/s, tool 380 / 208 / 146 tok/s). First token is a cold prefill of the whole prompt. "Start" is TWinkling `2739a8e`. Every Phase 3 run kept >= 460 MiB free VRAM on WDDM and matched or beat quality: 4/4 at 16K (ALL-128, zero spill), 3/4 at 128K (recall/tool/decode pass; start build scored 2/4 on the same 1536-token fixture), 4/4 code, tool, recall and decode at 256K. [Data and method](benchmarks/rtx5080/long-context/results.json)

## v3 (1 Dec 2026): several chats decoded together

v3 decodes up to `--batch-slots N` chats in one pass (N = 1 to 7, default 4 on the `128k`/`256k` profiles). The first chat keeps DSpark drafting; the others ride along as one extra row each in the same forward pass, so the experts and dense weights they need are read once for all of them. Memory is borrowed, not reserved: the full-attention KV grows with the conversation (`--elastic-kv`), the VRAM it leaves free holds ~500 more experts (2.2 GB), and a batched chat's slot is mapped only while it runs. Before a long prompt needs the room, experts go back to host RAM (no copy) and, if still short, a batched chat is paused and resumed later with an unchanged answer. Free VRAM never goes below `--vram-floor-mib` (450).

Same PC and session, 256K recipe with vision, Quiet mode, v2 against v3 (`--batch-slots 4`). Each chat sends a different prompt at the same moment and gets 256-384 tokens back:

| Chats | v2 total tok/s | v3 total tok/s | v2 first token p95 | v3 first token p95 | v2 tok/J | v3 tok/J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (2K prompt) | 138 | **221** | 0.38 s | **0.29 s** | 1.15 | **1.52** |
| 2 (2K) | 114 | **188** | 3.39 s | **0.60 s** | 1.03 | **1.46** |
| 3 (2K) | 118 | **218** | 7.24 s | **0.91 s** | 1.05 | **1.60** |
| 4 (2K) | 108 | **230** | 10.62 s | **1.24 s** | 0.96 | **1.69** |
| 1 (20K prompt) | 75 | **97** | 2.46 s | **1.98 s** | 0.62 | **0.68** |
| 2 (20K) | 76 | **93** | 7.35 s | **4.33 s** | 0.59 | **0.65** |
| 4 (20K) | 76 | **97** | 17.49 s | **9.45 s** | 0.58 | **0.67** |

Total tok/s counts every chat's tokens over the wall time of the whole batch, prefill included. Single chat decode (rbench, six prompts) went from 173 to 244 tok/s, almost all of it from the extra resident experts. Temperature-0 answers of a single chat are identical to v2 (6/6). A batched chat is sampled without drafting; against the drafting chat it differs as much as v2's own draft widths differ from each other (KL 0.0126 vs 0.0122, top-1 94.1% both, 11,886 positions), because 4-bit cached keys and in-pass keys round differently. Long prompts still pass needle recall at 16K, 64K and 128K. A 30-minute soak with four chats, a 64K recall job alongside and random cancels finished 407 chats, cancelled 102, recalled 74/74, with no errors and at least 841 MiB free. A 229K prompt arriving mid-batch paused one batched chat and resumed it afterwards. Up to 7 slots work, but past 4 the total barely grows (4: 232, 7: 243 tok/s), so 4 is the default. Single chat, repeated A/B: decode 172-173 vs 244 tok/s, 39K prefill 5.25 vs 4.35 s.

## v2 (1 Dec 2026): prefill, a second lane, power modes

Same PC and session, old build (p3, 27 Nov) against v2, 256K recipe with vision:

| | p3 | v2 | Change |
| --- | ---: | ---: | ---: |
| Prefill, 16K | 7,196 tok/s | **8,156 tok/s** | +13% |
| Prefill, 64K | 6,389 tok/s | **7,288 tok/s** | +14% |
| Prefill, 128K | 5,455 tok/s | **6,211 tok/s** | +14% |
| First token, 128K | 23.9 s | **20.9 s** | −13% |
| Short chat during a 48K prefill, first token | 7.9 s | **0.7 s** | −91% |
| Decode, same six prompts | 141 tok/s | 144 tok/s | within noise |

The second lane is `--short-slot-ctx 8192` (or `INGINE_SHORT_SLOT_CTX`): a bounded 8K slot that takes short requests at prefill chunk boundaries. v2 maps `enable_thinking=false` to `reasoning_effort=none`, which changes the prompt by two tokens; pin the effort when comparing decode across builds.

Decode against GPU clock (core cap set with `nvidia-smi -lgc`, 250 W limit, board power sampled every 100 ms). The card never reaches 250 W, so raising the watt limit changes nothing:

| Clock cap | Decode | GPU power | Tokens per joule | 39K prefill |
| --- | ---: | ---: | ---: | ---: |
| 1,800 MHz | 158 tok/s | 101 W | 1.16 | 5.7 s |
| **2,100 MHz** | **173 tok/s** | **108 W** | **1.18** | 5.2 s |
| 2,400 MHz | 181 tok/s | 123 W | 1.08 | 4.9 s |
| none | 186 tok/s | 147 W | 0.93 | 4.6 s |

Copy-heavy code edit (rename a parameter across a 40-function module, 1,500 tokens out): DSpark accepts 6.9 of 7 drafts per round, 231 tok/s sampled. `--suffix-draft` lowers it to 207 tok/s, so it stays off. A follow-up turn on a 36K-token conversation reuses the whole prefix (35,844 tokens) and answers in 0.46 s. In v2, concurrent decode was still serial: 2-4 simultaneous chats shared about 155-173 tok/s (v3 above fixes this).

## Decode

![Decode tok/s at 16K, 128K and 256K for the start build, Phase 1 and Phase 3](benchmarks/rtx5080/long-context/decode.svg)

Decode more than doubled at every depth. Most of it came in Phase 1: split-K attention that works without 16-CTA clusters (the 5080's GPCs hold 12 SMs), lossless VRAM reclaim so more experts fit on the card, and K4/V4 global KV so long contexts leave room for weights. Phase 2 left decode unchanged within noise (318 vs 290 tok/s at 16K spans the run-to-run spread).

## Time to first token

![Cold first-token seconds at 16K, 128K and 256K](benchmarks/rtx5080/long-context/first-token.svg)

Phase 2 rebuilt prefill: FP8 tensor-core GEMMs for the dense layers, tensor-core attention, expert uploads overlapped with compute in staged chunks, and a 4-bit LM head path. A 128K prompt now starts answering in 20 seconds instead of 75.

## How close to the hardware limit

![Breakdown of one 16K decode round: MoE experts 49%, dense GEMV 20%, glue 12%, ring attention 11%, full attention 4%, DSpark 2.5%](benchmarks/rtx5080/long-context/decode-profile.svg)

One 16K decode round (a DSpark draft plus verify, about 2.8 accepted tokens) takes 10.3 to 10.9 ms. Reading the bytes it needs at the 5080's measured 893 GB/s takes about 7.5 ms, so decode runs at roughly 73% of the memory-bandwidth ceiling. The expert and dense GEMVs already stream near the roofline. What remains is small-kernel latency, each piece worth 3 to 5% at most.

## Run it

Linux x86-64 or Windows with WSL2 (tested on Ubuntu 26.04 under WSL2). You need a CUDA 13-capable NVIDIA driver, a C++20 compiler, Git and curl, plus about 40 GB of disk and system RAM for the download and conversion. The CUDA toolkit and model pack are pinned in [runtime-manifest.json](runtime-manifest.json).

```bash
git clone https://github.com/fortun8te/TWinkling-2-Mini-RTX5080.git
cd TWinkling-2-Mini-RTX5080
bash scripts/setup-5080.sh
TWINKLING_PROFILE=128k bash scripts/rtx5080/serve-5080.sh
```

Setup builds the SM120a server, verifies the model download and converts layers 20 to 23 to NVFP4 with CPU PyTorch. Keep the downloaded checkpoint in place: the converted directory links to its unchanged files.

| `TWINKLING_PROFILE` | Context | Expert placement | KV cache | Use it for |
| --- | --- | --- | --- | --- |
| `32k` | 32K | **ALL-128** on GPU (0 spill, 6-bit packed scales) | FP8 K, 4-bit V, elastic | fastest chat and coding |
| `64k` (default) | 64K | default plan | FP8 | general use |
| `128k` | 128K | 2,770 hot + 139 arena-lent = 2,909/3,072 decode | 4-bit K and V | large repos and documents |
| `256k` | 256K | 2,501 hot + 139 arena-lent = 2,640/3,072 decode | 4-bit K and V | whole codebases |

The `32k`, `128k` and `256k` profiles are the recipes used for the long-context tests. Every profile keeps all experts and the original model behaviour; placement only decides which experts live in VRAM.

### Known limits

- Layers 20 to 23 ship as MXFP8 and are converted to NVFP4. Quality checks so far compare against the converted model, not the original MXFP8 layers.
- At 128K and 256K the KV cache is 4-bit (K4/V4) so the weights fit. Recall and reasoning at depth have only been checked on small fixtures (4 tasks per depth); use NInfer or a 32K/64K profile with FP8 KV for quality-critical long documents.
- Headline decode is a coding task with DSpark drafting. Recall and tool runs are faster; open prose and chat have not been measured.
- No multi-hour soak under a busy desktop yet. Free VRAM stays around 460 to 740 MiB, which is thin on Windows (WDDM).

### Images

TWinkling is text-only by default. Enable vision and the 8 GiB shared-prefix cache with

```bash
TWINKLING_VISION=1 TWINKLING_PREFIX_CACHE_MIB=8192 TWINKLING_PROFILE=256k bash scripts/rtx5080/serve-5080.sh
```

The launcher selects the 256K vision expert plan. Set `INGINE_VISION_ON_DEMAND=0` to keep the tower resident.

```bash
curl --fail http://127.0.0.1:18298/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-abliterated","messages":[{"role":"user","content":"Reply with the number after 6."}],"max_tokens":32}'
```

The server speaks the OpenAI API, binds to loopback and can batch concurrent chats with `--batch-slots`. `TWINKLING_PORT`, `TWINKLING_MODEL_DIR`, `TWINKLING_CONTEXT`, `TWINKLING_PREFILL_CHUNK`, `TWINKLING_KV=fp8|v4|k4` and `TWINKLING_PARK_HOST_MIB` override the profile. Keep a conversation's prefix identical and append new turns to reuse its prefill checkpoint.

## What's inside

- **SM120 kernels for 16 GB.** Software grid barriers instead of 16-CTA clusters, split-K attention sized for 84 SMs, CUDA Graphs with conditional nodes and programmatic dependent launch for decode.
- **Tiered experts.** A calibrated plan keeps the most-routed experts in VRAM and the rest in pinned host RAM. Four MXFP8 expert layers are requantized to NVFP4.
- **Streaming prefill.** Host experts upload in staged chunks while attention and dense GEMMs run, with FP8 tensor-core GEMMs and tensor-core attention.
- **Compact KV.** FP8, FP8-K/4-bit-V and full K4/V4 global caches, with elastic paging at short context.
- **DSpark speculative decoding** with batched verify on the target model.

## Tried and measured, off by default

Every lever below was built, checked against an FP64 or reference oracle, and A/B tested on the 5080. None beat the defaults on real tasks, so each stays behind a flag for anyone who wants to push further.

| Experiment | Result | Flag |
| --- | --- | --- |
| DFlash2 block-diffusion drafter (ported from Frankengine) | 1.95 → 4.72 tokens per verify on copy-heavy replay, no gain on real coding tasks | `--dflash2 DIR` |
| GSQ-RCO IQ3_S experts, whole model resident in 10.8 GB | Fits easily, but KL 0.040 vs NVFP4, top-1 agreement 90%, no decode gain | `INGINE_GGUF_EXPERTS=path` |
| 4-bit (NVFP4) dense weights | KL 0.030, top-1 91.4%; quality cost outweighs a ~7% speed estimate | `INGINE_SIM_NVFP4_DENSE=1` |
| FP8 sliding-window ring caches | Reclaims ~80 MiB, but raises KL 0.0083 → 0.0105 (top-1 95.2% → 94.5%); kept opt-in | `INGINE_RING_FP8=1` |
| Split-K ring attention | Passes the oracle, time-neutral per decode round | `INGINE_RING_SPLITK=1` |
| 8-CTA cluster gates, DSpark thresholds 0.7/0.9 | No gain or within noise | n/a |
| Suffix (copy) drafting | 231 → 207 tok/s on a copy-heavy edit; DSpark already near 7/7 | `--suffix-draft` |
| cp.async draft attention | 13.87 vs 13.73 ms per round, removed | n/a |

## Earlier 64K benchmarks

At a 280 W limit, the 64K eight-block build reached 180.1 tok/s on the chat fixture, 165.8 tok/s on the code fixture and 4,162 tok/s prefill on a 20K-token prompt. Against Strata on the same 5080 at 250 W: 141.9 vs 145.7 tok/s on chat and 145.3 vs 173.0 tok/s on code, with different quantizations and context sizes. [64K details](benchmarks/rtx5080/README.md) · [Strata comparison](benchmarks/rtx5080/strata-comparison.json)

Use [qualify_long.py](benchmarks/rtx5080/qualify_long.py) against an isolated loopback server to check prompt depth, exact recall, coding and tool round-trips for your own placement and cache settings, and watch free VRAM during both load and generation. Charts regenerate from data with `python3 benchmarks/rtx5080/long-context/plot.py`.

## Source and license

TWinkling keeps ingine's Apache-2.0 engine and third-party notices. The DFlash2 drafter is adapted from [Frankengine](https://github.com/Alexintosh/Frankengine) (Apache-2.0) and the GGUF dot products from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). See [LICENSE](LICENSE) and [NOTICE](NOTICE). The checkpoint is fetched from the upstream [model pack](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine). The base [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) model is by Thinking Machines Lab.
