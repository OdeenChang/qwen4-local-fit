Qwen4-35B-A3B Local Auto-Tuner Kit (v2.1)
==========================================
Web Calculator: https://odeenchang.github.io/qwen4-local-fit/
GitHub Repo:    https://github.com/OdeenChang/qwen4-local-fit

Quick Start (Python 3.8+, zero external dependencies):
  python3 qwen4_auto_tuner.py

Examples:
  # Auto-detect your NVIDIA / AMD / Apple Silicon GPU + RAM (32K Q8_0 KV):
  python3 qwen4_auto_tuner.py

  # 128K context + MTP speculative decoding:
  python3 qwen4_auto_tuner.py --ctx 131072 --kv q8_0 --mtp

  # Override hardware or pick a specific quant:
  python3 qwen4_auto_tuner.py --vram 16 --ram 32 --quant UD-Q4_K_XL --ctx 131072 --mtp

Outputs 3 ready-to-run llama-server (b12973+) commands:
  1. Static MoE Split (-ot + --fit off) — smoothest desktop UI responsiveness
  2. Dynamic MoE GPU Cache (-ngl 99 --cpu-moe --fit off --moe-cache-mib) — zero double-allocation
  3. Auto-Fit + Conservative MoE Cache (--fit on --fit-target 640 --moe-cache-mib <= 2048)
