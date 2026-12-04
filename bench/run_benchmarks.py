#!/usr/bin/env python3
"""
RTX 5060 8GB Laptop + 14 GiB Usable RAM + Samsung PM9C1a NVMe Benchmark Suite
for Qwen4-35B-A3B (UD-IQ2_XXS + Engram IQ4_NL)

Collects:
1. Real llama-bench / llama-cli runs comparing:
   - MoE-Aware (-ngl 99 -ot) vs Naive (-ngl)
   - Engram lazy SSD (--lazy-mode auto) vs RAM offload impact
   - Prefill depth-latency sweep (d = 256, 512, 1024, 2048, 4096, 8192, 16384 tokens)
     to fit T(d) = alpha + beta*d for Paper B (Hybrid 30 DeltaNet + 10 QSA vs Dense Qwen2.5-7B!)
   - Peak VRAM (nvidia-smi), Peak RSS RAM (/proc/<pid>/status), NVMe read bytes (/proc/<pid>/io)
2. Exports:
   - JSON & CSV into bench/results/rtx5060_qwen4_bench.json & .csv
   - Copy into /home/odeen/01-projects/prefix-cache-theory/qwen4_profiling/ for Paper B!
"""
import os, sys, re, csv, json, time, shutil, subprocess, threading

ROOT = "/home/odeen/01-projects/qwen4-local-fit"
BIN_DIR = f"{ROOT}/bench/llama-bin/llama-b12973"
CUDART_DIR = f"{ROOT}/bench/llama-bin/cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64"
MODEL = f"{ROOT}/bench/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT_DIR = f"{ROOT}/bench/results"
PAPER_B_DIR = "/home/odeen/01-projects/prefix-cache-theory/qwen4_profiling"

ENV = os.environ.copy()
ENV["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{CUDART_DIR}:" + ENV.get("LD_LIBRARY_PATH", "")

def get_gpu_mem_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=3
        ).strip()
        used, free = [int(x.strip()) for x in out.split(",")]
        return used, free
    except Exception:
        return 0, 0

def read_proc_stats(pid):
    rss_kb = 0
    read_bytes = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    rss_kb = max(rss_kb, int(line.split()[1]))
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    read_bytes = int(line.split()[1])
    except Exception:
        pass
    return rss_kb / 1024.0, read_bytes / 1e6  # MiB, MB

def run_monitored(cmd, timeout=240):
    base_vram, _ = get_gpu_mem_mib()
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV)
    peak_vram = base_vram
    peak_rss_mib = 0.0
    max_io_mb = 0.0
    stop = threading.Event()

    def monitor():
        nonlocal peak_vram, peak_rss_mib, max_io_mb
        while not stop.is_set() and proc.poll() is None:
            v, _ = get_gpu_mem_mib()
            if v > peak_vram:
                peak_vram = v
            rss, io_mb = read_proc_stats(proc.pid)
            if rss > peak_rss_mib:
                peak_rss_mib = rss
            if io_mb > max_io_mb:
                max_io_mb = io_mb
            time.sleep(0.25)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
    finally:
        stop.set()
        th.join(timeout=2)

    elapsed = time.time() - t0
    return {
        "rc": proc.returncode,
        "elapsed_s": round(elapsed, 2),
        "base_vram_mib": base_vram,
        "peak_vram_mib": peak_vram,
        "delta_vram_mib": max(0, peak_vram - base_vram),
        "peak_rss_mib": round(peak_rss_mib, 1),
        "disk_read_mb": round(max_io_mb, 1),
        "stdout": stdout,
        "stderr": stderr,
    }

def parse_llama_completion_timings(text):
    # Matches llama.cpp timing lines:
    # prompt eval time =  1234.56 ms /   512 tokens (    2.41 ms per token,   414.72 tokens per second)
    #        eval time =  5678.90 ms /    64 tokens (   88.73 ms per token,    11.27 tokens per second)
    pp_ms = pp_tok = pp_tps = tg_ms = tg_tok = tg_tps = None
    m1 = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second", text)
    if m1:
        pp_ms, pp_tok, pp_tps = float(m1.group(1)), int(m1.group(2)), float(m1.group(3))
    m2 = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second", text)
    if not m2:
        m2 = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second", text)
    if m2:
        tg_ms, tg_tok, tg_tps = float(m2.group(1)), int(m2.group(2)), float(m2.group(3))
    # Also check llama-cli new format: [ Prompt: 123.4 t/s | Generation: 12.3 t/s ]
    if pp_tps is None:
        m3 = re.search(r"Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s", text)
        if m3:
            pp_tps, tg_tps = float(m3.group(1)), float(m3.group(2))
    return {"pp_ms": pp_ms, "pp_tok": pp_tok, "pp_tps": pp_tps, "tg_ms": tg_ms, "tg_tok": tg_tok, "tg_tps": tg_tps}

def bench_nvme():
    """Measure Samsung PM9C1a NVMe direct sequential & 256KB/4KB random read/write for Paper B."""
    path = f"{OUT_DIR}/_nvme_probe.bin"
    size_mb = 512
    buf = os.urandom(4 * 1024 * 1024)
    # Sequential write with fsync
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        for _ in range(size_mb // 4):
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    seq_w_gbs = (size_mb / 1024.0) / (time.perf_counter() - t0)

    # Drop page cache for this file via posix_fadvise(DONTNEED) before reading
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    t0 = time.perf_counter()
    tot = 0
    while True:
        chunk = os.read(fd, 4 * 1024 * 1024)
        if not chunk:
            break
        tot += len(chunk)
    seq_r_gbs = (tot / 1e9) / (time.perf_counter() - t0)

    # Random 256KB reads (typical KV block granularity)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    import random
    rng = random.Random(42)
    n_blocks = (size_mb * 1024) // 256
    offsets = [rng.randrange(n_blocks) * 262144 for _ in range(512)]
    t0 = time.perf_counter()
    for off in offsets:
        os.pread(fd, 262144, off)
    rand256k_r_gbs = (512 * 262144 / 1e9) / (time.perf_counter() - t0)

    # Random 4KB reads (typical Engram n-gram row lookup granularity!)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    n_4k = (size_mb * 1024) // 4
    offs4k = [rng.randrange(n_4k) * 4096 for _ in range(2000)]
    t0 = time.perf_counter()
    for off in offs4k:
        os.pread(fd, 4096, off)
    dt4k = time.perf_counter() - t0
    rand4k_iops = 2000 / dt4k
    rand4k_lat_us = (dt4k / 2000) * 1e6

    os.close(fd)
    os.remove(path)
    return {
        "seq_write_GBs": round(seq_w_gbs, 2),
        "seq_read_GBs": round(seq_r_gbs, 2),
        "rand256k_read_GBs": round(rand256k_r_gbs, 2),
        "rand4k_read_IOPS": round(rand4k_iops, 0),
        "rand4k_read_lat_us": round(rand4k_lat_us, 1),
    }

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PAPER_B_DIR, exist_ok=True)

    print("=== 1. NVMe SSD Baseline (Samsung PM9C1a) ===", flush=True)
    nvme = bench_nvme()
    print(json.dumps(nvme, indent=2), flush=True)

    if not os.path.exists(MODEL):
        print(f"Model not found yet at {MODEL}. Exiting after NVMe probe.")
        with open(f"{OUT_DIR}/nvme_baseline.json", "w") as f:
            json.dump(nvme, f, indent=2)
        return

    used_vram, free_vram = get_gpu_mem_mib()
    print(f"\n=== GPU State: used={used_vram} MiB, free={free_vram} MiB ===", flush=True)

    # Choose safe -ot configs based on available VRAM!
    # In UD-IQ2_XXS: nonExp=2.10 GB + compute/KV ~0.9 GB = ~3.0 GB. Each routed expert layer = ~0.238 GB.
    # Let's test:
    # A) MoE-Aware All-Experts-CPU (-ngl 99 -ot "\.ffn_.*_exps\.=CPU") — ultra safe even with 4.5GB free VRAM!
    # B) MoE-Aware Hybrid Split (put K layers of routed experts on GPU depending on free VRAM)
    # C) Naive -ngl 12 (traditional layer split for apples-to-apples comparison)
    # D) Depth-latency prefill sweep on config A/B (for Paper B!)
    free_gb = free_vram / 1024.0
    k_gpu = max(0, min(16, int((free_gb - 3.3) / 0.25)))
    print(f"Auto-computed safe GPU routed expert layers for {free_gb:.2f} GB free VRAM: k_gpu={k_gpu}", flush=True)

    def range_re(start, end):
        parts = []
        for tens in range(start // 10, end // 10 + 1):
            lo = start % 10 if tens == start // 10 else 0
            hi = end % 10 if tens == end // 10 else 9
            pref = "" if tens == 0 else str(tens)
            if lo == hi: parts.append(f"{pref}{lo}")
            elif lo == 0 and hi == 9 and tens > 0: parts.append(f"{pref}[0-9]")
            else: parts.append(f"{pref}[{lo}-{hi}]")
        return parts[0] if len(parts) == 1 else "(" + "|".join(parts) + ")"

    llama_cli = f"{BIN_DIR}/llama-completion" if os.path.exists(f"{BIN_DIR}/llama-completion") else f"{BIN_DIR}/llama-cli"
    llama_bench = f"{BIN_DIR}/llama-bench"

    prompt_short = (
        "You are a systems researcher analyzing hybrid linear-attention and sparse-attention LLM architectures. "
        "Given a 40-layer Mixture-of-Experts model with 30 Gated DeltaNet layers, 10 Qwen Sparse Attention layers "
        "(2 KV heads, head_dim 256), 256 routed experts (8 active per token), and a 20.5B parameter per-layer n-gram "
        "embedding table (Engram) lazy-loaded from NVMe SSD, explain in clear technical detail how three-tier memory "
        "placement across 8 GB GPU VRAM, 14 GiB host DRAM, and PCIe Gen4 NVMe avoids OOM while sustaining interactive "
        "decode throughput. Cover attention state scaling, routed expert tensor overrides (-ot), and NVMe page-cache behavior.\n\n"
        "Answer:"
    )

    experiments = [
        {
            "name": "MoE-Aware (All Attn/DeltaNet GPU, Routed Exps CPU, Engram NVMe)",
            "short": "UD-IQ2_XXS · -ngl 99 -ot exps=CPU",
            "ctx": 32768,
            "cmd": [
                llama_cli, "-m", MODEL,
                "-ngl", "99", "-fa", "on", "--lazy-mode", "auto",
                "-ot", r"\.ffn_.*_exps\.=CPU",
                "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
                "-t", "12", "-n", "128", "-no-cnv",
                "--no-display-prompt", "-p", prompt_short
            ]
        },
        {
            "name": "MoE-Aware 128K Context (Hybrid KV Proof on 8GB GPU)",
            "short": "UD-IQ2_XXS · 128K ctx · Q8_0 KV",
            "ctx": 131072,
            "cmd": [
                llama_cli, "-m", MODEL,
                "-ngl", "99", "-fa", "on", "--lazy-mode", "auto",
                "-ot", r"\.ffn_.*_exps\.=CPU",
                "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0",
                "-t", "12", "-n", "128", "-no-cnv",
                "--no-display-prompt", "-p", prompt_short
            ]
        },
        {
            "name": "Naive Layer Split (-ngl 10, No -ot MoE Override)",
            "short": "UD-IQ2_XXS · Naive -ngl 10",
            "ctx": 32768,
            "cmd": [
                llama_cli, "-m", MODEL,
                "-ngl", "10", "-fa", "on", "--lazy-mode", "auto",
                "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
                "-t", "12", "-n", "128", "-no-cnv",
                "--no-display-prompt", "-p", prompt_short
            ]
        },
    ]

    if k_gpu >= 3:
        re_str = range_re(k_gpu, 40)
        experiments.insert(1, {
            "name": f"MoE-Aware Hybrid ({k_gpu}/41 Routed Expert Layers on GPU + Engram NVMe)",
            "short": f"UD-IQ2_XXS · {k_gpu}/41 MoE GPU (-ot)",
            "ctx": 32768,
            "cmd": [
                llama_cli, "-m", MODEL,
                "-ngl", "99", "-fa", "on", "--lazy-mode", "auto",
                "-ot", f"blk\\.{re_str}\\.ffn_.*_exps\\.=CPU",
                "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
                "-t", "12", "-n", "128", "-no-cnv",
                "--no-display-prompt", "-p", prompt_short
            ]
        })

    results = []
    for exp in experiments:
        print(f"\n>>> Running: {exp['name']}", flush=True)
        res = run_monitored(exp["cmd"], timeout=240)
        combined = res["stdout"] + "\n" + res["stderr"]
        timings = parse_llama_completion_timings(combined)
        rec = {
            "name": exp["name"],
            "short": exp["short"],
            "ctx": exp["ctx"],
            "rc": res["rc"],
            "elapsed_s": res["elapsed_s"],
            "peak_vram_mib": res["peak_vram_mib"],
            "delta_vram_mib": res["delta_vram_mib"],
            "peak_rss_mib": res["peak_rss_mib"],
            "disk_read_mb": res["disk_read_mb"],
            **timings
        }
        results.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
        if res["rc"] != 0:
            print("STDERR TAIL:", res["stderr"][-600:], flush=True)

    # 2. Paper B Prefill Depth-Latency Sweep using llama-bench!
    depth_sweep = []
    if os.path.exists(llama_bench):
        print("\n=== 2. Paper B Prefill Depth-Latency Sweep (llama-bench) ===", flush=True)
        cmd = [
            llama_bench, "-m", MODEL,
            "-ngl", "99", "-fa", "on", "-lzm", "auto",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-ot", r"\.ffn_.*_exps\.=CPU",
            "-t", "12", "-r", "2",
            "-p", "256,512,1024,2048,4096,8192",
            "-n", "64",
            "-o", "json"
        ]
        res = run_monitored(cmd, timeout=360)
        if res["rc"] == 0:
            try:
                depth_sweep = json.loads(res["stdout"])
                print(f"Captured {len(depth_sweep)} llama-bench records!", flush=True)
            except Exception as e:
                print("Failed parsing llama-bench json:", e, res["stdout"][:400], flush=True)
        else:
            print("llama-bench failed:", res["stderr"][-600:], flush=True)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, GB206)",
            "cpu": "Intel Core i7-14650HX (16C/24T)",
            "ram_usable_gib": 14.0,
            "nvme": "SAMSUNG MZVL81T0HELB-00BTW (PM9C1a PCIe Gen4 NVMe)",
            "nvme_bench": nvme
        },
        "llama_build": "b12973 (CUDA 12.8)",
        "model": "unsloth/Qwen4-35B-A3B-GGUF (UD-IQ2_XXS + Engram IQ4_NL)",
        "runs": results,
        "llama_bench_sweep": depth_sweep
    }

    for dest in [f"{OUT_DIR}/rtx5060_qwen4_bench.json", f"{PAPER_B_DIR}/rtx5060_qwen4_bench.json"]:
        with open(dest, "w") as f:
            json.dump(payload, f, indent=2)
    print(f"\nSaved full benchmark JSON to {OUT_DIR}/rtx5060_qwen4_bench.json and {PAPER_B_DIR}/rtx5060_qwen4_bench.json", flush=True)

if __name__ == "__main__":
    main()
