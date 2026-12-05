#!/usr/bin/env python3
"""
Qwen4-35B-A3B Local Auto-Tuner & Hardware Probe (v2.2)
Zero external dependencies (Python 3.8+ stdlib only).

Detects your GPU VRAM (NVIDIA / AMD / Apple Silicon), usable System RAM,
and CPU thread count, then computes byte-exact Qwen4-35B-A3B offload plans
comparing:
  1) Static MoE Layer Split (-ot + --fit off)  [Best Desktop UX]
  2) Dynamic MoE GPU Cache (--cpu-moe --fit off --moe-cache-mib)
  3) Auto-Fit + Conservative MoE Cache (--fit on --moe-cache-mib <= 2048)

Usage:
  python3 qwen4_auto_tuner.py
  python3 qwen4_auto_tuner.py --ctx 131072 --kv q8_0 --mtp
  python3 qwen4_auto_tuner.py --vram 16 --ram 32 --quant UD-Q4_K_XL
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

# Exact per-layer routed-expert sizes, generated from data.js.  Average-size
# math over-packs the 8 GB RTX 5060 (19 layers at 32K) and proposes the
# 14/41 split at 128K that was measured to CUDA-OOM.
LAYER_ROUTED = {}
try:
    with open(Path(__file__).resolve().parent / "layer_routed.json", encoding="utf-8") as _handle:
        LAYER_ROUTED = json.load(_handle)
except (OSError, ValueError):
    LAYER_ROUTED = {}


def layer_sizes_for(quant):
    sizes = LAYER_ROUTED.get(quant["name"])
    if sizes and len(sizes) == quant["n_layers"]:
        return sizes
    return [quant["routed"] / quant["n_layers"]] * quant["n_layers"]


def normalize_quant_name(name):
    value = name.strip().lower()
    if value.startswith("ud-"):
        value = value[3:]
    return value.replace("-", "_")


# Exact parsed tensor breakdown (GB) from official unsloth/Qwen4-35B-A3B-GGUF headers
QUANTS = [
    {"name": "UD-IQ1_S",   "backbone": 9.74,  "non_exp": 1.89, "routed": 7.85,  "engram": 11.52, "engram_type": "IQ4_NL", "n_layers": 41},
    {"name": "UD-IQ2_XXS", "backbone": 11.87, "non_exp": 2.10, "routed": 9.76,  "engram": 11.52, "engram_type": "IQ4_NL", "n_layers": 41},
    {"name": "UD-IQ2_XS",  "backbone": 13.70, "non_exp": 2.18, "routed": 11.52, "engram": 11.52, "engram_type": "IQ4_NL", "n_layers": 41},
    {"name": "UD-Q2_K_XL", "backbone": 15.65, "non_exp": 2.29, "routed": 13.36, "engram": 11.52, "engram_type": "IQ4_NL", "n_layers": 41},
    {"name": "UD-IQ3_XXS", "backbone": 16.47, "non_exp": 2.31, "routed": 14.16, "engram": 11.52, "engram_type": "IQ4_NL", "n_layers": 41},
    {"name": "UD-Q3_K_XL", "backbone": 19.35, "non_exp": 2.48, "routed": 16.87, "engram": 15.36, "engram_type": "Q5_1",   "n_layers": 41},
    {"name": "UD-Q4_K_XL", "backbone": 22.80, "non_exp": 2.61, "routed": 20.19, "engram": 15.36, "engram_type": "Q5_1",   "n_layers": 41},
    {"name": "UD-Q5_K_XL", "backbone": 26.86, "non_exp": 2.86, "routed": 24.00, "engram": 21.76, "engram_type": "Q8_0",   "n_layers": 41},
    {"name": "UD-Q6_K",    "backbone": 29.18, "non_exp": 3.04, "routed": 26.14, "engram": 21.76, "engram_type": "Q8_0",   "n_layers": 41},
    {"name": "UD-Q8_K_XL", "backbone": 40.52, "non_exp": 3.74, "routed": 36.78, "engram": 21.76, "engram_type": "Q8_0",   "n_layers": 41},
]

KV_BYTES_PER_TOK = {
    "f16":  20544.0,  # 10 QSA layers + compressed indexer
    "q8_0": 10944.0,
    "q4_0":  5824.0,
}
DELTANET_STATE_GB = 0.0625  # 62.5 MiB fixed per slot across 30 DeltaNet layers


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip()
    except Exception:
        return ""


def detect_hardware():
    sys_os = platform.system()
    cpu_threads = os.cpu_count() or 8
    ram_gb = 16.0
    vram_gb = 0.0
    gpu_name = "CPU-Only (no discrete GPU detected)"
    unified = False

    # Detect RAM
    if sys_os == "Linux" and os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = kb / (1024 * 1024)
                    break
    elif sys_os == "Darwin":
        mem_b = run_cmd(["sysctl", "-n", "hw.memsize"])
        if mem_b.isdigit():
            ram_gb = int(mem_b) / (1024 ** 3)
        chip = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if "Apple" in chip:
            unified = True
            vram_gb = ram_gb * 0.75
            gpu_name = f"{chip} (Unified Memory)"
    elif sys_os == "Windows":
        out = run_cmd(["wmic", "ComputerSystem", "get", "TotalPhysicalMemory"])
        nums = re.findall(r"\d+", out)
        if nums:
            ram_gb = int(nums[0]) / (1024 ** 3)

    # Detect NVIDIA GPU
    if not unified and shutil.which("nvidia-smi"):
        nv = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        if nv:
            parts = [p.strip() for p in nv.splitlines()[0].split(",")]
            if len(parts) >= 2 and parts[1].isdigit():
                gpu_name = parts[0]
                vram_gb = int(parts[1]) / 1024.0

    # Detect AMD GPU (Linux sysfs / rocm-smi)
    if not unified and vram_gb == 0.0 and sys_os == "Linux":
        for card in sorted(os.listdir("/sys/class/drm")) if os.path.exists("/sys/class/drm") else []:
            p = f"/sys/class/drm/{card}/device/mem_info_vram_total"
            if os.path.exists(p):
                try:
                    vb = int(open(p).read().strip())
                    if vb > 1024 ** 3:
                        vram_gb = vb / (1024 ** 3)
                        gpu_name = f"AMD GPU ({card}, Vulkan/ROCm)"
                        break
                except Exception:
                    pass

    return {
        "os": sys_os,
        "cpu_threads": cpu_threads,
        "ram_gb": ram_gb,
        "vram_gb": vram_gb,
        "gpu_name": gpu_name,
        "unified": unified,
    }


def build_layer_regex(start, end):
    if start > end:
        return ""
    parts = []
    for tens in range(start // 10, end // 10 + 1):
        lo = start % 10 if tens == start // 10 else 0
        hi = end % 10 if tens == end // 10 else 9
        prefix = "" if tens == 0 else str(tens)
        if lo == hi:
            parts.append(f"{prefix}{lo}")
        elif lo == 0 and hi == 9 and tens > 0:
            parts.append(f"{prefix}[0-9]")
        else:
            parts.append(f"{prefix}[{lo}-{hi}]")
    return parts[0] if len(parts) == 1 else f"({'|'.join(parts)})"


def pick_best_quant(vram_gb, ram_gb, unified, ctx, kv, os_vram_res, os_ram_res, safety_margin=0.0):
    kv_gb = (ctx * KV_BYTES_PER_TOK[kv]) / 1e9 + DELTANET_STATE_GB
    buf_gb = 0.55 if ctx <= 32768 else (0.85 if ctx <= 131072 else 1.25)
    usable_vram = max(0.0, vram_gb - os_vram_res)
    usable_ram = max(0.0, ram_gb - os_ram_res)

    best = QUANTS[0]
    for q in QUANTS:
        if unified:
            if q["backbone"] + kv_gb + buf_gb + 0.35 <= ram_gb * 0.78:
                best = q
        else:
            base_gpu = q["non_exp"] + kv_gb + buf_gb
            rem_vram = max(0.0, usable_vram - base_gpu - max(0.0, safety_margin))
            gpu_routed = min(q["routed"], rem_vram)
            cpu_routed = max(0.0, q["routed"] - gpu_routed)
            ram_need = cpu_routed + 0.35  # + Engram hot page cache
            if usable_vram >= base_gpu and ram_need <= usable_ram:
                best = q
    return best, kv_gb, buf_gb


def main():
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Hardware Probe & Auto-Tuner")
    ap.add_argument("--vram", type=float, default=None, help="Override GPU VRAM in GB")
    ap.add_argument("--ram", type=float, default=None, help="Override System RAM in GB")
    ap.add_argument("--quant", type=str, default=None, help="Specific quant (e.g. UD-IQ2_XXS, UD-Q4_K_XL)")
    ap.add_argument("--ctx", type=int, default=32768, help="Context length (default: 32768)")
    ap.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default="q8_0", help="KV cache quant (default: q8_0)")
    ap.add_argument("--mtp", action="store_true", help="Enable MTP speculative decoding (--spec-type draft-mtp)")
    ap.add_argument("--os-vram", type=float, default=1.2, help="Desktop VRAM reserve in GB (default: 1.2)")
    ap.add_argument("--os-ram", type=float, default=3.5, help="OS RAM reserve in GB (default: 3.5)")
    ap.add_argument("--safety-margin", type=float, default=0.75,
                    help="Extra VRAM kept free for CUDA context/driver/batch scratch in GB (default: 0.75)")
    args = ap.parse_args()

    hw = detect_hardware()
    vram_gb = args.vram if args.vram is not None else hw["vram_gb"]
    ram_gb = args.ram if args.ram is not None else hw["ram_gb"]
    unified = hw["unified"] and args.vram is None
    threads = max(4, min(16, hw["cpu_threads"] // 2))

    best_q, kv_gb, buf_gb = pick_best_quant(
        vram_gb, ram_gb, unified, args.ctx, args.kv,
        args.os_vram, args.os_ram, args.safety_margin,
    )
    if args.quant:
        wanted = normalize_quant_name(args.quant)
        matches = [q for q in QUANTS if normalize_quant_name(q["name"]) == wanted]
        if not matches:
            sys.exit(f"Unknown quant '{args.quant}'. Choices: {', '.join(q['name'] for q in QUANTS)}")
        q = matches[0]
    else:
        q = best_q

    model_file = f"./Qwen4-35B-A3B-GGUF/{q['name']}/Qwen4-35B-A3B-{q['name']}-00001-of-00002.gguf"
    usable_vram = max(0.0, vram_gb - args.os_vram)
    base_gpu = q["non_exp"] + kv_gb + buf_gb
    rem_vram = max(0.0, usable_vram - base_gpu)
    safety = max(0.0, args.safety_margin)
    rem_layers = max(0.0, rem_vram - safety)
    gpu_routed_layers = 0
    gpu_routed_gb = 0.0
    if unified:
        gpu_routed_layers = q["n_layers"]
        gpu_routed_gb = q["routed"]
    else:
        for layer_gb in layer_sizes_for(q):
            if gpu_routed_gb + layer_gb > rem_layers:
                break
            gpu_routed_gb += layer_gb
            gpu_routed_layers += 1

    dyn_cache_mib = min(4096, max(0, int(((rem_vram - 0.75) * 1024) // 256) * 256))
    fit_cache_mib = min(2048, max(0, int(((rem_vram - 0.625) * 0.45 * 1024) // 256) * 256))
    mtp_str = " --spec-type draft-mtp --spec-draft-n-max 2" if args.mtp else ""

    print("=" * 78)
    print(" Qwen4-35B-A3B Local Auto-Tuner (v2.2) — https://odeenchang.github.io/qwen4-local-fit/")
    print("=" * 78)
    print(f" Detected Hardware : {hw['gpu_name']} | VRAM={vram_gb:.1f} GB | RAM={ram_gb:.1f} GB | Threads={hw['cpu_threads']}")
    print(f" Selected Quant    : {q['name']} (Backbone {q['backbone']:.2f} GB = Non-Exp {q['non_exp']:.2f}G + Routed {q['routed']:.2f}G)")
    print(f" Engram (NVMe)     : {q['engram']:.2f} GB ({q['engram_type']}, lazy-loaded via --lazy-mode auto)")
    print(f" Hybrid KV + SSM   : {kv_gb*1024:.0f} MB at {args.ctx//1024}K ({args.kv.upper()}) — 30 DeltaNet + 10 QSA layers")
    print(f" Safety margin     : {safety:.2f} GB beyond the desktop reserve (CUDA context + batch scratch)")
    print("=" * 78)

    print("\n[0] Download exact files (Hugging Face CLI):")
    print(f"hf download unsloth/Qwen4-35B-A3B-GGUF --include \"{q['name']}/*\" --local-dir ./Qwen4-35B-A3B-GGUF\n")

    if unified or gpu_routed_layers >= q["n_layers"]:
        print("[1] Full GPU / Unified Memory Command:")
        print(
            f"./llama-server -m {model_file} -ngl 99 --fit off -fa on --jinja "
            f"--load-mode none --lazy-mode auto -c {args.ctx} -ctk {args.kv} -ctv {args.kv} "
            f"-np 1 -t {threads}{mtp_str} --host 127.0.0.1 --port 8080"
        )
    else:
        if gpu_routed_layers == 0:
            ot_flag = '-ot "\\.ffn_.*_exps\\.=CPU"'
        else:
            ot_flag = f'-ot "blk\\.{build_layer_regex(gpu_routed_layers, q["n_layers"] - 1)}\\.ffn_.*_exps\\.=CPU"'

        print(f"[1] Static MoE Split (-ot, --fit off) [Recommended for Smooth Desktop UX — {gpu_routed_layers}/{q['n_layers']} GPU expert layers]:")
        print(
            f"./llama-server -m {model_file} -ngl 99 --fit off -fa on --jinja {ot_flag} "
            f"--load-mode none --lazy-mode auto -c {args.ctx} -ctk {args.kv} -ctv {args.kv} "
            f"-np 1 -t {threads}{mtp_str} --host 127.0.0.1 --port 8080\n"
        )

        print(f"[2] Dynamic MoE GPU Cache (--cpu-moe --fit off --moe-cache-mib {dyn_cache_mib}) [Zero double-allocation]:")
        print(
            f"./llama-server -m {model_file} -ngl 99 --cpu-moe --fit off -fa on --jinja "
            f"--moe-cache-mib {dyn_cache_mib} --load-mode none --lazy-mode auto "
            f"-c {args.ctx} -ctk {args.kv} -ctv {args.kv} -np 1 -t {threads}{mtp_str} --host 127.0.0.1 --port 8080\n"
        )

        print(f"[3] Auto-Fit + Conservative MoE Cache (--fit on --fit-target 640 --moe-cache-mib {fit_cache_mib}):")
        print(
            f"./llama-server -m {model_file} --fit on --fit-target 640 -fa on --jinja "
            f"--moe-cache-mib {fit_cache_mib} --load-mode none --lazy-mode auto "
            f"-c {args.ctx} -ctk {args.kv} -ctv {args.kv} -np 1 -t {threads}{mtp_str} --host 127.0.0.1 --port 8080"
        )


if __name__ == "__main__":
    main()
