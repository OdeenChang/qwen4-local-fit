# Launch Posts Draft — Qwen4-35B-A3B Local Fit & Offload Calculator

> Update the `[BENCHMARK_*]` placeholders right after running `bench/run_benchmarks.py`, then post while Qwen4-35B-A3B launch traffic is peaking!

---

## 1. Reddit `r/LocalLLaMA` Post

**Title**:
`I parsed all 21 Qwen4-35B-A3B GGUF headers and built a 3-tier (VRAM + RAM + Engram NVMe) calculator — plus real RTX 5060 8GB + 16GB RAM benchmarks`

**Body**:
Generic VRAM calculators get Qwen4-35B-A3B completely wrong because they ignore three things unique to this architecture:

1. **Non-expert weights are tiny (`1.89 – 3.04 GB`)**: Parsing the actual GGUF headers of `unsloth/Qwen4-35B-A3B-GGUF` and `ggml-org/Qwen4-35B-A3B-GGUF`, **82–88% of the backbone is routed MoE experts** (`blk.*.ffn_*_exps.weight`). Keeping all 40 layers of Attention + Gated DeltaNet + Shared Experts + KV cache on GPU and offloading only excess routed experts (`-ot`) is way faster than naive `-ngl`.
2. **3:1 Hybrid Attention KV Cache**: 30 of 40 layers are Gated DeltaNet (fixed **~62.5 MB/slot** recurrent state, independent of context length). Only 10 layers allocate KV cache (`2 KV heads × 256 head_dim` → **20.1 KiB/tok FP16**, **10.7 KiB/tok Q8_0**). At 128K Q8_0 context, total cache is only **~1.46 GB** (~75% smaller than a standard 40-layer GQA model).
3. **20.5B Engram Table (`--lazy-mode auto` / `--ple`)**: The 11.5–41 GB `per_layer_token_embd` table stays lazy-loaded on NVMe SSD rather than bloating RAM/VRAM.

**Live Tool (100% client-side, open-source Apache-2.0)**:
- Web Calculator: https://odeenchang.github.io/qwen4-local-fit/
- GitHub Repo + Benchmark Scripts: https://github.com/OdeenChang/qwen4-local-fit

**Features**:
- Exact byte sizes parsed from all 21 official Unsloth & ggml-org GGUF headers (including per-layer routed expert sizes)
- Auto-generates exact `-ot "blk.(...).ffn_.*_exps.=CPU"` regex for your GPU/RAM headroom
- Supports `--ple` Engram table mix-and-match (`IQ4_NL` / `Q5_1` / `Q8_0` / `BF16`), vision `mmproj`, MTP speculative decoding, and Unified Memory (Apple Silicon)

**Real Low-Spec Test (`RTX 5060 8GB Laptop + 14 GiB Usable RAM + PCIe Gen4 NVMe`, `llama.cpp b12973 CUDA 12.8`, `UD-IQ2_XXS` + `Engram IQ4_NL`)**:
- **Filled 32K, 13/41 routed expert layers on GPU, Q8_0 KV**: `6.12 GiB` peak VRAM → **`36.47 tok/s`** decode (single cold run).
- **Filled 64K, same placement**: `6.55 GiB` peak VRAM → **`26.17 tok/s`** decode (single cold run).
- **Filled 128K, all routed experts on CPU**: `4.85 GiB` peak VRAM → **`19.35 tok/s`** decode (single cold run).
- **Optimized filled 128K, 13/41 routed expert layers on GPU + 16 threads**: `7.43 GiB` peak VRAM → **`22.13 tok/s`** decode and **`851.64 tok/s`** prefill (3 runs + warmup).

Decode is measured only after filling the stated context (`llama-bench -d` + 128 generated tokens); prefill is measured separately. These replace earlier short-request allocation probes, which were not filled-context benchmarks.

Would love feedback on any edge cases (especially Apple Silicon unified wired limits or multi-GPU `--tensor-split`)!

---

## 2. Hacker News (`Show HN`)

**Title**:
`Show HN: Byte-exact 3-tier (VRAM + RAM + NVMe Engram) calculator for Qwen4-35B-A3B`

**Comment**:
Built a zero-dependency client-side planner for running Alibaba's newly released Qwen4-35B-A3B locally on constrained consumer hardware. Instead of rough `params × bits` heuristics, it uses exact tensor footprints parsed from all 21 official Unsloth and ggml-org GGUF headers, models the 3:1 Gated DeltaNet + Qwen Sparse Attention KV cache explicitly, accounts for NVMe-offloaded Engram n-gram tables (`--lazy-mode auto`), and generates exact `llama.cpp` `-ot` routed-expert offload regexes.

Verified on an 8GB RTX 5060 Laptop + 14 GiB usable RAM + NVMe SSD (`UD-IQ2_XXS` + `Engram IQ4_NL`, `llama.cpp b12973 CUDA 12.8`). After actually filling the context, decode measured **36.47 tok/s at 32K**, **26.17 tok/s at 64K**, and **22.13 tok/s at 128K** with the optimized 13-layer expert split. The 128K result used 16 threads and 3 warmed runs; the 32K/64K figures are single cold runs. Earlier short-request allocation probes are not presented as filled-context performance.

Live tool: https://odeenchang.github.io/qwen4-local-fit/
Source (Apache-2.0): https://github.com/OdeenChang/qwen4-local-fit

---

## 3. Fiverr / Upwork Quick Gig Title (Optional Step 3 Fast-Track)

**Title**:
`I will deploy and optimize Qwen4-35B-A3B locally or on cloud GPU with llama.cpp and Engram SSD offload`
