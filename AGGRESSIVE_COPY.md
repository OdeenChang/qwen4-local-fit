# Aggressive Launch Copy — Ready to Adapt

> 规则：对应功能必须先上线、文案里的每个数字必须能在仓库复现。下面是草稿，不代表这些功能已经全部发布。

## 1. GitHub Issue #1 — 发布后回复

```text
Implemented: the OS / Desktop Reserve selector now has a “Custom…” option with independent VRAM and RAM inputs (decimal GB supported).

Your 3 GB VRAM reserve scenario is covered, and the extra reserved memory flows through the fit verdict, layer split, and memory charts. I also added regression tests for the built-in presets, custom values, and all 21 quants.

Thanks for the concrete feature request — this makes the calculator much more useful for machines running other GPU services.
```

## 2. 网站高意图服务 CTA

### OOM / TIGHT 状态

```text
Hardware tight? You can either rent a cloud GPU for a few hours, or have your exact local config debugged for you.

48H Remote Config Fix — $99
One machine, one runtime, a final copy-paste command, and two revision rounds. Async only; no screen sharing or account credentials required.
```

按钮：

```text
Get My Config Fixed — $99
```

### 正常状态

```text
Want a reproducible speed report instead of guessing from model size?
Run the three offload strategies on your own GPU and export the results.
```

按钮：

```text
Get the Benchmark Pro Pack — Launch Price $19
```

## 3. Ko-fi Pro Pack 商品草稿

**Title**

```text
Qwen4-35B-A3B Local Benchmark Pro Pack — llama.cpp Offload & Speed Reports
```

**Launch price**

```text
$19 launch / $29 standard. One-time purchase, not a subscription.
```

**Description**

```text
Stop guessing which Qwen4 offload flags are fastest on your machine.

The Pro Pack runs reproducible comparisons of:
1. Static routed-expert splitting (-ot, --fit off)
2. Dynamic MoE GPU caching (--cpu-moe --moe-cache-mib)
3. Auto-Fit with a conservative MoE cache (--fit on --fit-target)

You get:
- A zero-dependency hardware probe and launch-command generator
- Linux/macOS/Windows quick-start entry points
- Reproducible prefill/decode and peak-memory measurements
- Raw CSV plus a shareable HTML report
- Exact model/runtime/context metadata, so a preallocated 128K probe is never mislabeled as a filled 128K-context run
- Known-good RTX 5060 and community-reported RX 6800 starting points, clearly labeled by source
- 30 days of updates for new Qwen4 runtime fixes and presets

The web calculator and basic Auto-Tuner remain free. This pack is for automated benchmarking, reports, curated presets, and updates. Source code remains Apache-2.0 where stated.

Requirements: Python 3.8+, a local llama.cpp b12973+ build, and the Qwen4 GGUF files you want to test. Cloud GPU and model download costs are not included.
```

**交付门槛：**上面每一项都要先存在并跑通；没做的条目先删掉，不能先卖空气。

## 4. Fiverr / Upwork 服务草稿

**Title**

```text
I will optimize Qwen4-35B-A3B on your local GPU or private server with llama.cpp
```

**Short offer**

```text
I will turn your GPU, RAM, storage, runtime logs, and target context into a tested Qwen4 deployment configuration.

Best for:
- 8GB–24GB consumer GPUs with limited system RAM
- MoE expert offload, Engram NVMe lazy-loading, and hybrid KV-cache sizing
- OOM, desktop stutter, slow decode, or confusing --fit / -ot / --moe-cache-mib interactions
- Private single-user or small-team llama-server deployments

$99 Remote Config Fix includes:
- Hardware and log review
- One recommended quant and runtime configuration
- A final copy-paste launch command
- Memory/speed trade-off notes
- Two asynchronous revision rounds within 48 hours

$499 Private Deployment Sprint adds model/runtime selection, baseline-versus-optimized benchmarks, deployment documentation, and a private-server handoff.

You run the commands on your own machine and share sanitized logs. No account passwords, private model weights, screen sharing, or face calls required. If the hardware cannot meet your target, you get the measured bottleneck and the cheapest viable alternatives rather than a fake guarantee.
```

## 5. Reddit r/LocalLLaMA 主帖草稿

**Title**

```text
I parsed all 21 Qwen4-35B-A3B GGUF headers and measured real filled-context decoding on an 8GB RTX 5060 — including 128K on 14 GiB usable RAM
```

**Body**

```text
Generic params × bits calculators miss the parts that matter most for Qwen4-35B-A3B:

1. Only 1.89–3.04 GB of the backbone is non-expert attention/DeltaNet/shared/embedding weights across the parsed quants. Most of the model is routed MoE experts, so -ot placement matters much more than naive -ngl.
2. The 20.5B Engram table can stay lazy-loaded on NVMe rather than being counted as one giant resident block.
3. Only 10 layers allocate conventional KV cache; the other 30 use a fixed recurrent state. This makes long-context memory math very different from dense GQA.

On my RTX 5060 8GB laptop with 14 GiB usable RAM, UD-IQ2_XXS, Q8_0 KV, and llama.cpp b12973:

- Filled 32K, 13/41 routed expert layers on GPU: 36.47 tok/s decode, 6.12 GiB peak VRAM (single cold run)
- Filled 64K, same placement: 26.17 tok/s decode, 6.55 GiB peak VRAM (single cold run)
- Filled 128K, all routed experts on CPU: 19.35 tok/s decode, 4.85 GiB peak VRAM (single cold run)
- Optimized filled 128K, 13/41 routed expert layers on GPU and 16 threads: 22.13 tok/s decode and 851.64 tok/s prefill (3 runs + warmup)

Decode is measured after filling the stated context with llama-bench -d, followed by 128 generated tokens. Prefill is a separate -p test. Earlier 163-token allocation probes have been removed from the performance table because they were not filled-context measurements.

I turned the parsed tensor data into a free client-side calculator that generates exact download and llama-server commands, including -ot, --cpu-moe --moe-cache-mib, --fit on, MTP, and custom VRAM/RAM reserves:

Tool: https://odeenchang.github.io/qwen4-local-fit/
Source and raw benchmark scripts: https://github.com/OdeenChang/qwen4-local-fit

I would especially like more real Vulkan/ROCm and Apple Silicon reports. If you post one, please include the runtime commit, quant, actual input/output token counts, and peak memory so we can compare like-for-like.
```

## 6. Hugging Face 已有讨论的实质更新

```text
Update: custom OS/service VRAM and RAM reserves are now implemented, alongside the earlier --cpu-moe / --moe-cache-mib, --fit, and MTP fixes. The new controls are covered by regression tests across all 21 parsed quants.

I also replaced the earlier short-request allocation probes with actual filled-context benchmarks. Decode is now measured after llama-bench -d fills 32K/64K/128K, and the table distinguishes single cold runs from the optimized 128K result with 3 runs + warmup.

Thanks again for the concrete RX 6800 feedback. I would like to add more community presets with runtime version, quant, actual input/output tokens, and peak-memory data attached; community-reported results will be labeled separately from measurements I reproduced myself.
```

如果线上表格尚未改完，先删去对应句子再发。

## 7. Show HN — 等下一轮明显功能完成后再用

**Title**

```text
Show HN: Exact memory planning and reproducible offload benchmarks for Qwen4 on consumer GPUs
```

**Comment**

```text
I built this after generic VRAM calculators proved misleading for Qwen4-35B-A3B. It parses actual GGUF tensor headers, models routed experts / Engram / hybrid DeltaNet-QSA cache separately, and generates llama.cpp commands for static -ot, dynamic MoE caching, and auto-fit.

The repository includes real RTX 5060 8GB measurements and scripts to reproduce them. Filled-context decode is measured separately from prompt prefill, with actual depths, output lengths, thread counts, warmup, and repetition counts stated for each row.

Tool: https://odeenchang.github.io/qwen4-local-fit/
Source: https://github.com/OdeenChang/qwen4-local-fit

I am currently looking for critical feedback on the memory model and more reproducible AMD / Apple Silicon results.
```

## 8. 每天结尾只记录这一张表

```text
Date:
Tool sessions:
Command copies:
Free kit downloads:
Pro sales-page clicks:
Pro paid orders / gross:
Service inquiries / paid orders / gross:
Cloud outbound clicks / confirmed commissions:
New reproducible hardware reports:
Tomorrow's single highest-leverage change:
```
