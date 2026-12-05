# Qwen4 Local Benchmark Pro Pack — v1.1.0

A zero-dependency Python 3.8+ toolkit for planning, launching, benchmarking,
and documenting Qwen4-35B-A3B deployments on consumer hardware.

The free web calculator answers "will it fit?" This pack answers "what exactly
do I run, what did it actually measure, and can I reproduce it?"

## Requirements

- Python 3.8+ (standard library only)
- A local `llama.cpp` build with `llama-server` and `llama-bench` (b12973+ recommended)
- The Qwen4 GGUF file(s) you want to test
- Optional: NVIDIA GPU for the telemetry sampler (`nvidia-smi`)

No account, API key, cloud service, or upload is used. Nothing is installed
as a system service.

## Quick start

```bash
# 1. Inspect the machine and optionally hash the model set
python3 qwen4_pro.py probe --model /models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

# 2. Generate three placement strategies (static -ot, CPU MoE, auto-fit)
python3 qwen4_pro.py plan --quant UD-IQ2_XXS --ctx 131072

# 3. Launch llama-server with the safe auto-fit profile
python3 qwen4_pro.py serve --model /models/Qwen4-...-00001-of-00002.gguf \
  --llama-server ./llama-server --mode fit --ctx 131072

# 4. Run filled-context prefill/decode comparisons and write CSV + HTML
python3 qwen4_pro.py bench --model /models/Qwen4-...-00001-of-00002.gguf \
  --llama-bench ./llama-bench --output-dir ./results --depth 32768

# 5. Regenerate reports from a saved JSON result
python3 qwen4_pro.py report ./results/pro_results.json
```

## The aggressive profile

"Aggressive" is a runtime strategy, not a separate model. It tells
`llama-server --fit on` to pack VRAM down to a 256 MiB margin:

```bash
python3 qwen4_pro.py serve \
  --model /models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --llama-server ./llama-server \
  --mode fit --fit-target 256 --ctx 131072
```

Use `--dry-run` first to print the exact command without launching.

Aggressive means less headroom, not guaranteed higher throughput. On an 8 GB
RTX 5060 the measured fastest filled-context configuration was static `-ot`
with 13/41 expert layers on GPU, Q8_0 KV, 16 threads: **22.13 tok/s decode**
and **851.64 tok/s prefill at 128K**. The fit profile is for when you want
the runtime to adapt to a machine you have not measured yet.

## Reference smoke run (not a leaderboard)

RTX 5060 Laptop 8 GB + 14 GB RAM, UD-IQ2_XXS, Q8_0 KV, 16 threads,
`--os-vram 2.0`, depth 4096, 1 repetition, no warmup:

| Mode | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| static `-ot` | 598.27 | **40.35** | 6,545 | 10,127 |
| cpu_moe `-ncmoe` | 224.00 | 28.45 | 4,387 | 11,423 |
| fit `-fitt 640` | **734.54** | 36.35 | 7,123 | 12,021 |

All six runs reported `backends: CUDA`. These are 4K numbers on one machine;
do not compare them to filled 128K results or to another GPU without matching
quant, runtime commit, depth, threads, and batch/ubatch.

## Safety model

The planner uses the exact per-layer routed-expert sizes from the same GGUF
tensor table as the web calculator (`layer_routed.json`), then keeps
`--safety-margin` GiB (default `0.75`) free beyond `--os-vram` for the CUDA
context, driver, compositor and batch/ubatch scratch.

Why this matters: on the measured 8 GB RTX 5060, a naive average-size split
proposed 14–15 expert layers at 128K. The 14-layer configuration was measured
to CUDA-OOM at batch 2048 / ubatch 512. Exact packing plus the safety margin
selects 13/41 at 32K on the measured machine and stays below the OOM boundary
at 128K. Raise `--safety-margin` if your desktop uses more VRAM; lower it only
if you have verified the headroom yourself.

## Commands

| Command | Purpose |
|---|---|
| `probe` | GPU, RAM, CPU threads, platform, llama.cpp on PATH, optional model hashes |
| `plan` | Three launch commands with exact layer split and safety margin |
| `serve` | Launch `llama-server` from a plan (dry-run supported) |
| `bench` | Filled-context prefill/decode runs with peak VRAM/RSS/disk telemetry |
| `report` | Rebuild CSV and HTML from a saved result |
| `diagnose` | Parse a llama.cpp log for known CUDA/OOM/runtime failures |
| `deploy` | Generate a host/container deployment bundle without installing it |

## GPU backend check

A CUDA build can silently fall back to CPU when `libcudart` / `libcublas` are
not on the loader path. That produces real-looking but ~10x slower numbers.
The runner:

- prepends a sibling `cudart-*` directory to `LD_LIBRARY_PATH` automatically;
- reads the `backends` field from every `llama-bench` record;
- marks the result **failed** if a discrete GPU is present but only `CPU`
  was loaded, unless you pass `--allow-cpu-fallback`.

Check `pro_results.json` for `"backends": "CUDA"` before publishing any number.

## Measurement rules

- Decode uses `llama-bench -d <filled depth> -p 0 -n <tokens>`.
- Prefill uses `llama-bench -p <depth> -n 0`.
- A short allocation probe is never labeled as a filled-context run.
- Each result records the model hash, runtime version, quant, context, threads,
  batch/ubatch, return code, stderr tail, and raw logs.
- Failed runs are kept in the report as failures, not silently dropped.

## Presets

`presets.json` contains explicitly sourced hardware starting points. A preset
marked `measured-on-maintainer-machine` was reproduced on the machine named in
the file. Community-reported presets must be labeled as such; do not present
them as first-party measurements.

## License

The Python toolkit and presets are provided under the same Apache-2.0 terms as
the public `qwen4-local-fit` repository. Benchmark data you generate is yours.
