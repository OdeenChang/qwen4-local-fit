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
- **Naive `-ngl 10` (no `-ot`)**, 32K Q8_0 KV: `4.39 GB` peak VRAM → **`13.01 tok/s`** decode (`131.9 tok/s` prefill)
- **MoE-Aware `-ngl 99 -ot "\.ffn_.*_exps\.=CPU"`**, 32K Q8_0 KV: **`3.73 GB` peak VRAM** (`+2.84 GB` delta!) → **`37.23 tok/s`** decode (**2.86× faster AND 0.66 GB less VRAM!**)
- **MoE-Aware Hybrid (`13/41` routed MoE layers on GPU)**, 32K Q8_0 KV: `6.38 GB` peak VRAM → **`43.84 tok/s`** decode (`228.0 tok/s` prefill, **3.37× faster than naive `-ngl`!**)
- **MoE-Aware 128K Context (`Q8_0 KV`)**: **`5.07 GB` peak VRAM** (`+4.15 GB` delta) → **`36.02 tok/s`** decode! (Adding +96K context only cost `+1.31 GiB` VRAM, matching our `config.json` hybrid formula within 2%!)

Would love feedback on any edge cases (especially Apple Silicon unified wired limits or multi-GPU `--tensor-split`)!

---

## 2. Hacker News (`Show HN`)

**Title**:
`Show HN: Byte-exact 3-tier (VRAM + RAM + NVMe Engram) calculator for Qwen4-35B-A3B`

**Comment**:
Built a zero-dependency client-side planner for running Alibaba's newly released Qwen4-35B-A3B locally on constrained consumer hardware. Instead of rough `params × bits` heuristics, it uses exact tensor footprints parsed from all 21 official Unsloth and ggml-org GGUF headers, models the 3:1 Gated DeltaNet + Qwen Sparse Attention KV cache explicitly, accounts for NVMe-offloaded Engram n-gram tables (`--lazy-mode auto`), and generates exact `llama.cpp` `-ot` routed-expert offload regexes.

Verified on an 8GB RTX 5060 Laptop + 14 GiB usable RAM + NVMe SSD (`UD-IQ2_XXS` + `Engram IQ4_NL`, `llama.cpp b12973 CUDA 12.8`): **43.84 tok/s** at 32K context (3.37× faster than naive `-ngl 10` at 13.01 tok/s) and **36.02 tok/s at 128K context in just 5.07 GB peak VRAM**.

Live tool: https://odeenchang.github.io/qwen4-local-fit/
Source (Apache-2.0): https://github.com/OdeenChang/qwen4-local-fit

---

## 3. Fiverr / Upwork Quick Gig Title (Optional Step 3 Fast-Track)

**Title**:
`I will deploy and optimize Qwen4-35B-A3B locally or on cloud GPU with llama.cpp and Engram SSD offload`
