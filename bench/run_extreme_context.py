#!/usr/bin/env python3
"""Run one real combined prompt+generation llama-bench test with resource telemetry."""

import argparse
import datetime
import json
import os
import signal
import subprocess
import threading
import time


BIN_DIR = "/home/odeen/01-projects/qwen4-local-fit/bench/llama-bin/llama-b12973"
CUDART_DIR = "/home/odeen/01-projects/qwen4-local-fit/bench/llama-bin/cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64"
LLAMA_BENCH = os.path.join(BIN_DIR, "llama-bench")


def mib_from_kib(value):
    return value / 1024.0


def read_meminfo():
    wanted = {"MemAvailable", "SwapTotal", "SwapFree", "MemTotal", "MemFree"}
    result = {}
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            key, raw = line.split(":", 1)
            if key in wanted:
                result[key] = mib_from_kib(int(raw.strip().split()[0]))
    result["SwapUsed"] = result["SwapTotal"] - result["SwapFree"]
    return result


def read_process(pid):
    result = {"rss_mib": 0.0, "hwm_mib": 0.0, "read_mb": 0.0}
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    result["rss_mib"] = mib_from_kib(int(line.split()[1]))
                elif line.startswith("VmHWM:"):
                    result["hwm_mib"] = mib_from_kib(int(line.split()[1]))
        with open(f"/proc/{pid}/io", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("read_bytes:"):
                    result["read_mb"] = int(line.split()[1]) / 1e6
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return result


def read_gpu():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=3,
    ).strip()
    total, used, free, utilization = [int(item.strip()) for item in output.split(",")]
    return {
        "total_mib": total,
        "used_mib": used,
        "free_mib": free,
        "utilization_percent": utilization,
    }


def range_regex(start, end):
    parts = []
    for tens in range(start // 10, end // 10 + 1):
        low = start % 10 if tens == start // 10 else 0
        high = end % 10 if tens == end // 10 else 9
        prefix = "" if tens == 0 else str(tens)
        if low == high:
            parts.append(f"{prefix}{low}")
        elif low == 0 and high == 9 and tens > 0:
            parts.append(f"{prefix}[0-9]")
        else:
            parts.append(f"{prefix}[{low}-{high}]")
    return parts[0] if len(parts) == 1 else "(" + "|".join(parts) + ")"


def service_state():
    try:
        return subprocess.check_output(
            ["systemctl", "is-active", "systemd-oomd.service"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError as error:
        return error.output.strip() or "inactive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--depth", type=int, help="Prefill this many tokens before a generation-only test")
    parser.add_argument("--gpu-expert-layers", type=int, required=True, choices=range(0, 41))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--kv-type", default="q8_0")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()

    if args.generation < 0:
        raise ValueError("Generation length cannot be negative")
    if args.depth is None:
        if args.prompt <= 0:
            raise ValueError("Prompt-only and combined tests require a positive prompt length")
        if args.generation == 0:
            mode = "prompt_only"
            test_args = ["-p", str(args.prompt), "-n", "0"]
            total_context = args.prompt
        else:
            mode = "combined_prompt_generation"
            test_args = ["-pg", f"{args.prompt},{args.generation}", "-p", "0", "-n", "0"]
            total_context = args.prompt + args.generation
    else:
        if args.prompt != 0 or args.depth <= 0 or args.generation <= 0:
            raise ValueError("Depth test requires --prompt 0, a positive --depth, and positive generation")
        mode = "generation_at_prefilled_depth"
        test_args = ["-d", str(args.depth), "-p", "0", "-n", str(args.generation)]
        total_context = args.depth + args.generation
    os.makedirs(args.output_dir, exist_ok=True)
    result_path = os.path.join(args.output_dir, args.label + ".json")
    if os.path.exists(result_path):
        raise FileExistsError(f"Refusing to overwrite {result_path}")

    if args.gpu_expert_layers == 0:
        override = r"\.ffn_.*_exps\.=CPU"
    else:
        override = rf"blk\.{range_regex(args.gpu_expert_layers, 40)}\.ffn_.*_exps\.=CPU"

    command = [
        LLAMA_BENCH,
        "-m", args.model,
        *test_args,
        "-r", str(args.repetitions),
        "-ngl", "99",
        "-fa", "on",
        "-lzm", "auto",
        "-ctk", args.kv_type,
        "-ctv", args.kv_type,
        "-ot", override,
        "-t", str(args.threads),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "-o", "json",
    ]
    if not args.warmup:
        command.insert(-2, "--no-warmup")
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{CUDART_DIR}:" + environment.get("LD_LIBRARY_PATH", "")

    stdout_path = os.path.join(args.output_dir, args.label + ".stdout.log")
    stderr_path = os.path.join(args.output_dir, args.label + ".stderr.log")
    telemetry_path = os.path.join(args.output_dir, args.label + ".samples.jsonl")
    started = datetime.datetime.now(datetime.timezone.utc).astimezone()
    result = {
        "label": args.label,
        "started_at": started.isoformat(),
        "command": command,
        "requested": {
            "mode": mode,
            "prompt_tokens": args.prompt,
            "prefilled_depth_tokens": args.depth or 0,
            "generation_tokens": args.generation,
            "total_context_tokens": total_context,
            "gpu_expert_layers": args.gpu_expert_layers,
            "tensor_override": override,
            "kv_type": args.kv_type,
            "threads": args.threads,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "repetitions": args.repetitions,
            "warmup": args.warmup,
        },
        "systemd_oomd_at_start": service_state(),
        "status": "starting",
    }
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    stop = threading.Event()
    telemetry = {
        "base_gpu_used_mib": None,
        "peak_gpu_used_mib": 0,
        "min_gpu_free_mib": None,
        "peak_gpu_utilization_percent": 0,
        "peak_process_rss_mib": 0.0,
        "peak_process_hwm_mib": 0.0,
        "min_system_mem_available_mib": None,
        "max_system_swap_used_mib": 0.0,
        "process_disk_read_mb": 0.0,
        "samples": 0,
    }

    with open(stdout_path, "w", encoding="utf-8") as stdout_file, open(stderr_path, "w", encoding="utf-8") as stderr_file, open(telemetry_path, "w", encoding="utf-8") as samples_file:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
            env=environment,
            start_new_session=True,
        )
        result["pid"] = process.pid
        result["status"] = "running"

        def monitor():
            while not stop.is_set() and process.poll() is None:
                sample = {"elapsed_s": round(time.monotonic() - start_monotonic, 3)}
                try:
                    gpu = read_gpu()
                    if telemetry["base_gpu_used_mib"] is None:
                        telemetry["base_gpu_used_mib"] = gpu["used_mib"]
                    telemetry["peak_gpu_used_mib"] = max(telemetry["peak_gpu_used_mib"], gpu["used_mib"])
                    telemetry["min_gpu_free_mib"] = gpu["free_mib"] if telemetry["min_gpu_free_mib"] is None else min(telemetry["min_gpu_free_mib"], gpu["free_mib"])
                    telemetry["peak_gpu_utilization_percent"] = max(telemetry["peak_gpu_utilization_percent"], gpu["utilization_percent"])
                    sample["gpu"] = gpu
                except Exception as error:
                    sample["gpu_error"] = str(error)
                memory = read_meminfo()
                telemetry["min_system_mem_available_mib"] = memory["MemAvailable"] if telemetry["min_system_mem_available_mib"] is None else min(telemetry["min_system_mem_available_mib"], memory["MemAvailable"])
                telemetry["max_system_swap_used_mib"] = max(telemetry["max_system_swap_used_mib"], memory["SwapUsed"])
                sample["memory"] = memory
                proc_stats = read_process(process.pid)
                telemetry["peak_process_rss_mib"] = max(telemetry["peak_process_rss_mib"], proc_stats["rss_mib"])
                telemetry["peak_process_hwm_mib"] = max(telemetry["peak_process_hwm_mib"], proc_stats["hwm_mib"])
                telemetry["process_disk_read_mb"] = max(telemetry["process_disk_read_mb"], proc_stats["read_mb"])
                sample["process"] = proc_stats
                samples_file.write(json.dumps(sample) + "\n")
                samples_file.flush()
                telemetry["samples"] += 1
                stop.wait(0.25)

        start_monotonic = time.monotonic()
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        timed_out = False
        try:
            return_code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            return_code = process.wait()
        finally:
            stop.set()
            monitor_thread.join(timeout=3)
            elapsed_s = time.monotonic() - start_monotonic

    with open(stdout_path, encoding="utf-8", errors="replace") as handle:
        stdout = handle.read()
    bench_records = None
    parse_error = None
    try:
        bench_records = json.loads(stdout)
    except json.JSONDecodeError as error:
        parse_error = str(error)

    result.update({
        "finished_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
        "elapsed_s": round(elapsed_s, 3),
        "return_code": return_code,
        "timed_out": timed_out,
        "status": "completed" if return_code == 0 and not timed_out else "failed",
        "telemetry": telemetry,
        "benchmark_records": bench_records,
        "benchmark_parse_error": parse_error,
        "stdout_log": stdout_path,
        "stderr_log": stderr_path,
        "telemetry_log": telemetry_path,
    })
    if result["telemetry"]["base_gpu_used_mib"] is not None:
        result["telemetry"]["delta_gpu_used_mib"] = max(0, result["telemetry"]["peak_gpu_used_mib"] - result["telemetry"]["base_gpu_used_mib"])
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
