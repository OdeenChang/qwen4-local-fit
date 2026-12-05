#!/usr/bin/env python3
"""Qwen4 Local Benchmark Pro Pack.

Zero-dependency Python 3.8+ toolkit for hardware probes, reproducible filled-
context llama-bench runs, offline reports, log diagnosis, and deployment files.
No result is uploaded and no system service is installed automatically.
"""
import argparse
import csv
import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

PRO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PRO_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "tools"))
from qwen4_auto_tuner import (  # noqa: E402
    QUANTS, KV_BYTES_PER_TOK, DELTANET_STATE_GB, build_layer_regex,
    detect_hardware, pick_best_quant,
)

VERSION = "1.1.0"
MODES = ("static", "cpu_moe", "fit")

# Exact per-layer routed-expert sizes, generated from data.js (the same
# tensor data the web calculator uses).  Packing these greedily is what
# avoids recommending a 14/41 split at 128K, which was measured to CUDA-OOM
# at the default batch 2048 / ubatch 512 on the 8 GB RTX 5060.
LAYER_ROUTED = {}
try:
    with open(PRO_DIR / "layer_routed.json", encoding="utf-8") as _handle:
        LAYER_ROUTED = json.load(_handle)
except (OSError, ValueError):
    LAYER_ROUTED = {}


def layer_sizes_for(quant):
    sizes = LAYER_ROUTED.get(quant["name"])
    if sizes and len(sizes) == quant["n_layers"]:
        return sizes
    return [quant["routed"] / quant["n_layers"]] * quant["n_layers"]
MODE_LABELS = {
    "static": "Static routed-expert split (-ot)",
    "cpu_moe": "CPU MoE layers (-ncmoe)",
    "fit": "Automatic memory fit (-fitt)",
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_text(command, timeout=8):
    try:
        completed = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware_probe():
    info = detect_hardware()
    info.update({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "llama_bench_on_path": shutil.which("llama-bench"),
        "llama_server_on_path": shutil.which("llama-server"),
    })
    if Path("/proc/meminfo").exists():
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    info["ram_available_gb"] = int(line.split()[1]) / (1024 * 1024)
                    break
    return info


def normalize_quant_name(name):
    """Accept both exact GGUF names and the short forms users type.

    Tests and issues often say ``IQ2_XXS`` or ``Q4_K_M`` while the Unsloth
    files are named ``UD-IQ2_XXS`` / ``UD-Q4_K_XL``.  Normalise case, the
    optional ``UD-`` prefix, and separators so either spelling resolves to
    the same tensor table.
    """
    value = name.strip().lower()
    if value.startswith("ud-"):
        value = value[3:]
    return value.replace("-", "_")


def get_quant(name):
    if not name:
        return None
    wanted = normalize_quant_name(name)
    for quant in QUANTS:
        if normalize_quant_name(quant["name"]) == wanted:
            return quant
    raise ValueError("Unknown quant %r. Choices: %s" % (name, ", ".join(q["name"] for q in QUANTS)))


def make_plan(args, model_path=None):
    hardware = hardware_probe()
    vram = args.vram if args.vram is not None else hardware["vram_gb"]
    ram = args.ram if args.ram is not None else hardware["ram_gb"]
    unified = hardware["unified"] and args.vram is None
    selected, _, _ = pick_best_quant(
        vram, ram, unified, args.ctx, args.kv, args.os_vram, args.os_ram,
        getattr(args, "safety_margin", 0.0),
    )
    quant = get_quant(getattr(args, "quant", None)) or selected
    cache_gb = (args.ctx * KV_BYTES_PER_TOK[args.kv]) / 1e9 + DELTANET_STATE_GB
    buffer_gb = 0.55 if args.ctx <= 32768 else (0.85 if args.ctx <= 131072 else 1.25)
    usable_vram = max(0.0, vram - args.os_vram)
    base_gpu = quant["non_exp"] + cache_gb + buffer_gb
    safety = max(0.0, getattr(args, "safety_margin", 0.75))
    remaining = max(0.0, usable_vram - base_gpu - safety)
    gpu_layers = 0
    gpu_routed_gb = 0.0
    if unified:
        gpu_layers = quant["n_layers"]
        gpu_routed_gb = quant["routed"]
    elif usable_vram >= base_gpu:
        # Greedy exact-layer packing, lowest layers first (the same order as
        # the measured -ot regex).  A fixed safety margin absorbs the CUDA
        # context, driver, compositor and batch/ubatch scratch that the
        # kernel-level tensor sum does not include.
        for layer_gb in layer_sizes_for(quant):
            if gpu_routed_gb + layer_gb > remaining:
                break
            gpu_routed_gb += layer_gb
            gpu_layers += 1
    threads = args.threads or max(1, min(16, hardware["cpu_threads"]))
    model = str(model_path or (
        "./Qwen4-35B-A3B-GGUF/%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf"
        % (quant["name"], quant["name"])
    ))
    if unified or gpu_layers >= quant["n_layers"]:
        override = ""
    elif gpu_layers == 0:
        override = r"\.ffn_.*_exps\.=CPU"
    else:
        override = "blk\\.%s\\.ffn_.*_exps\\.=CPU" % build_layer_regex(
            gpu_layers, quant["n_layers"] - 1,
        )
    dynamic_cache = min(4096, max(0, int(((remaining - 0.75) * 1024) // 256) * 256))
    fit_cache = min(2048, max(0, int(((remaining - 0.625) * 0.45 * 1024) // 256) * 256))
    return {
        "hardware": hardware,
        "vram_gb": vram,
        "ram_gb": ram,
        "unified": unified,
        "quant": quant,
        "ctx": args.ctx,
        "kv": args.kv,
        "threads": threads,
        "cache_gb": cache_gb,
        "buffer_gb": buffer_gb,
        "base_gpu_gb": base_gpu,
        "safety_margin_gb": safety,
        "gpu_expert_layers": gpu_layers,
        "gpu_routed_gb": gpu_routed_gb,
        "tensor_override": override,
        "dynamic_cache_mib": dynamic_cache,
        "fit_cache_mib": fit_cache,
        "fit_target_mib": args.fit_target,
        "model": model,
        "gpu_base_fits": unified or usable_vram >= base_gpu,
    }


def server_flags(plan, mode="static"):
    if mode == "static" and not plan["gpu_base_fits"]:
        raise ValueError("Non-expert weights + cache do not fit the VRAM budget; choose a smaller quant or lower context")
    flags = []
    if mode == "static":
        flags += ["-ngl", "99", "--fit", "off"]
        if plan["tensor_override"]:
            flags += ["-ot", plan["tensor_override"]]
    elif mode in ("dynamic", "cpu_moe"):
        flags += [
            "-ngl", "99", "--cpu-moe", "--fit", "off",
            "--moe-cache-mib", str(plan["dynamic_cache_mib"]),
        ]
    elif mode == "fit":
        flags += [
            "-ngl", "99", "--fit", "on", "--fit-target", str(plan["fit_target_mib"]),
            "--moe-cache-mib", str(plan["fit_cache_mib"]),
        ]
    else:
        raise ValueError("Unknown server mode: " + mode)
    flags += [
        "-fa", "on", "--jinja", "--load-mode", "none", "--lazy-mode", "auto",
        "-c", str(plan["ctx"]), "-ctk", plan["kv"], "-ctv", plan["kv"],
        "-np", "1", "-t", str(plan["threads"]),
    ]
    return flags


def server_command(plan, mode, binary="./llama-server", model=None, host="127.0.0.1", port=8080):
    return [binary, "-m", model or plan["model"]] + server_flags(plan, mode) + [
        "--host", host, "--port", str(port),
    ]


def model_file_set(path):
    entry = Path(path).resolve()
    if not entry.is_file():
        raise ValueError("Model file does not exist: " + str(entry))
    match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", entry.name)
    if not match:
        return [entry]
    index, count = int(match.group(1)), int(match.group(2))
    if index != 1 or count < 2:
        return [entry]
    files = []
    for shard in range(1, count + 1):
        name = re.sub(
            r"-\d{5}-of-\d{5}\.gguf$",
            "-%05d-of-%05d.gguf" % (shard, count), entry.name,
        )
        shard_path = entry.with_name(name)
        if not shard_path.is_file():
            raise ValueError("Missing model shard: " + str(shard_path))
        files.append(shard_path)
    return files


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def model_metadata(path, skip_hash=False):
    files = model_file_set(path)
    records = []
    for item in files:
        record = {"path": str(item), "size_bytes": item.stat().st_size}
        if not skip_hash:
            record["sha256"] = sha256_file(item)
        records.append(record)
    result = {
        "entry_path": str(files[0]),
        "files": records,
        "total_size_bytes": sum(item["size_bytes"] for item in records),
    }
    if not skip_hash:
        manifest = "\n".join(item["sha256"] for item in records).encode("ascii")
        result["model_set_sha256"] = hashlib.sha256(manifest).hexdigest()
    return result


def read_gpu():
    if not shutil.which("nvidia-smi"):
        return None
    output = run_text([
        "nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], timeout=3)
    try:
        total, used, free, utilization = [int(x.strip()) for x in output.splitlines()[0].split(",")]
        return {"total_mib": total, "used_mib": used, "free_mib": free, "utilization_percent": utilization}
    except (ValueError, IndexError):
        return None


def read_process(pid):
    result = {"rss_mib": None, "read_bytes": None}
    status = Path("/proc/%d/status" % pid)
    if status.exists():
        try:
            with open(status, encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("VmHWM:"):
                        result["rss_mib"] = int(line.split()[1]) / 1024.0
                    elif line.startswith("VmRSS:") and result["rss_mib"] is None:
                        result["rss_mib"] = int(line.split()[1]) / 1024.0
            with open("/proc/%d/io" % pid, encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("read_bytes:"):
                        result["read_bytes"] = int(line.split()[1])
                        break
            return result
        except (OSError, ValueError):
            return result
    if shutil.which("ps"):
        output = run_text(["ps", "-o", "rss=", "-p", str(pid)], timeout=2)
        try:
            result["rss_mib"] = int(output.strip()) / 1024.0
        except ValueError:
            pass
    return result


def benchmark_command(plan, args, mode, kind):
    command = [str(Path(args.llama_bench).resolve()), "-m", str(Path(args.model).resolve())]
    if kind == "prefill":
        command += ["-p", str(args.depth), "-n", "0"]
    elif kind == "decode":
        command += ["-d", str(args.depth), "-p", "0", "-n", str(args.generation)]
    else:
        raise ValueError("Unknown benchmark kind: " + kind)
    if mode == "static":
        if not plan["gpu_base_fits"]:
            raise ValueError("Static GPU base does not fit; lower quant/context or increase usable VRAM")
        command += ["-ngl", "99"]
        if plan["tensor_override"]:
            command += ["-ot", plan["tensor_override"]]
    elif mode == "cpu_moe":
        command += ["-ngl", "99", "-ncmoe", str(max(0, plan["quant"]["n_layers"] - 1))]
    elif mode == "fit":
        command += [
            "-ngl", "99", "-fitt", str(plan["fit_target_mib"]),
            "-fitc", str(args.depth + args.generation),
        ]
    else:
        raise ValueError("Unknown mode: " + mode)
    command += [
        "-r", str(args.repetitions), "-fa", "on", "-lzm", "auto",
        "-ctk", args.kv, "-ctv", args.kv, "-t", str(plan["threads"]),
        "-b", str(args.batch), "-ub", str(args.ubatch), "-o", "json",
    ]
    if not args.warmup:
        command.append("--no-warmup")
    return command


GPU_BACKENDS = ("CUDA", "ROCm", "HIP", "Vulkan", "Metal", "SYCL")


def benchmark_env(binary):
    """Return an environment that can load a bundled CUDA runtime.

    Upstream llama.cpp Linux bundles keep libcudart/libcublas in a sibling
    ``cudart-*`` directory.  Without it the CUDA backend silently fails to
    load and llama-bench runs on CPU, producing plausible-looking but ~10x
    slower numbers.  Prepending that directory makes the run reproducible
    without asking the user to export LD_LIBRARY_PATH manually.
    """
    env = os.environ.copy()
    binary_path = Path(binary).resolve()
    for base in (binary_path.parent, binary_path.parent.parent):
        for candidate in base.glob("cudart-*"):
            if (candidate / "libcudart.so.12").exists():
                current = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = str(candidate) + (":" + current if current else "")
                return env
    return env


def backend_is_valid(backends, hardware):
    """Reject a silent CPU fallback when a discrete GPU is present."""
    if not backends:
        return True  # Older llama.cpp builds do not report the backend.
    present = [name for name in GPU_BACKENDS if name in backends]
    if present:
        return True
    if hardware.get("unified"):
        return True  # CPU is a valid (slow) choice on a unified-memory Mac.
    gpu = hardware.get("gpu_name") or ""
    if "NVIDIA" in gpu:
        return False
    if "AMD" in gpu or "Radeon" in gpu:
        return False
    return True


def terminate_process(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
    process.kill()


def run_one(command, output_dir, label, timeout):
    paths = {
        "stdout": output_dir / (label + ".stdout.log"),
        "stderr": output_dir / (label + ".stderr.log"),
        "samples": output_dir / (label + ".samples.jsonl"),
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))
    started = time.monotonic()
    telemetry = {
        "base_gpu_used_mib": None, "peak_gpu_used_mib": None,
        "min_gpu_free_mib": None, "peak_gpu_utilization_percent": None,
        "peak_process_rss_mib": None, "process_disk_read_bytes": None,
    }
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    with open(paths["stdout"], "w", encoding="utf-8") as stdout_file, \
            open(paths["stderr"], "w", encoding="utf-8") as stderr_file, \
            open(paths["samples"], "w", encoding="utf-8") as samples_file:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stdout_file,
            stderr=stderr_file, env=benchmark_env(command[0]), **popen_kwargs
        )
        stop = threading.Event()

        def monitor():
            while not stop.is_set() and process.poll() is None:
                sample = {"elapsed_s": round(time.monotonic() - started, 3)}
                gpu = read_gpu()
                if gpu:
                    sample["gpu"] = gpu
                    for key, gpu_key, operation in (
                        ("base_gpu_used_mib", "used_mib", "base"),
                        ("peak_gpu_used_mib", "used_mib", "max"),
                        ("min_gpu_free_mib", "free_mib", "min"),
                        ("peak_gpu_utilization_percent", "utilization_percent", "max"),
                    ):
                        old = telemetry[key]
                        if old is None or operation == "base":
                            telemetry[key] = gpu[gpu_key]
                        elif operation == "max":
                            telemetry[key] = max(old, gpu[gpu_key])
                        elif operation == "min":
                            telemetry[key] = min(old, gpu[gpu_key])
                proc = read_process(process.pid)
                sample["process"] = proc
                if proc["rss_mib"] is not None:
                    old = telemetry["peak_process_rss_mib"]
                    telemetry["peak_process_rss_mib"] = proc["rss_mib"] if old is None else max(old, proc["rss_mib"])
                if proc["read_bytes"] is not None:
                    old = telemetry["process_disk_read_bytes"]
                    telemetry["process_disk_read_bytes"] = proc["read_bytes"] if old is None else max(old, proc["read_bytes"])
                samples_file.write(json.dumps(sample) + "\n")
                samples_file.flush()
                stop.wait(0.25)

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        timed_out = False
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process(process)
            return_code = process.wait()
        finally:
            stop.set()
            monitor_thread.join(timeout=3)
    with open(paths["stdout"], encoding="utf-8", errors="replace") as handle:
        stdout = handle.read()
    with open(paths["stderr"], encoding="utf-8", errors="replace") as handle:
        stderr = handle.read()
    records = None
    parse_error = None
    try:
        records = json.loads(stdout)
    except json.JSONDecodeError as error:
        parse_error = str(error)
    return {
        "label": label,
        "command": command,
        "pid": process.pid,
        "return_code": return_code,
        "timed_out": timed_out,
        "status": "completed" if return_code == 0 and not timed_out else "failed",
        "elapsed_s": round(time.monotonic() - started, 3),
        "benchmark_records": records,
        "benchmark_parse_error": parse_error,
        "stderr_tail": stderr[-2000:],
        "stdout_log": paths["stdout"].name,
        "stderr_log": paths["stderr"].name,
        "telemetry_log": paths["samples"].name,
        "telemetry": telemetry,
    }


def flatten_result(result):
    record = (result.get("benchmark_records") or [{}])[0]
    telemetry = result["telemetry"]
    n_prompt = record.get("n_prompt")
    n_gen = record.get("n_gen")
    n_depth = record.get("n_depth")
    total = None
    if n_prompt:
        total = n_prompt
    elif n_depth is not None and n_gen is not None:
        total = n_depth + n_gen
    return {
        "label": result["label"], "mode": result["mode"], "kind": result["kind"],
        "status": result["status"], "return_code": result["return_code"],
        "elapsed_s": result["elapsed_s"], "n_prompt": n_prompt, "n_gen": n_gen,
        "n_depth": n_depth, "total_context_tokens": total,
        "avg_tok_s": record.get("avg_ts"), "stddev_tok_s": record.get("stddev_ts"),
        "samples_tok_s": record.get("samples_ts"),
        "peak_vram_mib": telemetry["peak_gpu_used_mib"],
        "peak_rss_mib": telemetry["peak_process_rss_mib"],
        "disk_read_bytes": telemetry["process_disk_read_bytes"],
        "runtime_commit": record.get("build_commit"),
        "runtime_build": record.get("build_number"),
        "backends": record.get("backends"),
    }


def write_reports(payload, output_dir, force=False):
    output_dir = Path(output_dir)
    json_path = output_dir / "pro_results.json"
    csv_path = output_dir / "pro_results.csv"
    html_path = output_dir / "pro_report.html"
    for path in (json_path, csv_path, html_path):
        if path.exists() and not force:
            raise FileExistsError("Refusing to overwrite " + str(path))
    rows = [flatten_result(item) for item in payload["results"]]
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    fields = [
        "label", "mode", "kind", "status", "return_code", "elapsed_s",
        "n_prompt", "n_gen", "n_depth", "total_context_tokens", "avg_tok_s",
        "stddev_tok_s", "samples_tok_s", "peak_vram_mib", "peak_rss_mib",
        "disk_read_bytes", "runtime_commit", "runtime_build", "backends",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    doc = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
           "<meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>Qwen4 Pro Benchmark Report</title><style>",
           "body{font:15px system-ui,sans-serif;max-width:1280px;margin:32px auto;padding:0 16px;color:#182230;background:#f6f8fb}",
           "h1,h2{color:#0d3b66}table{border-collapse:collapse;width:100%;background:white;font-size:13px}",
           "th,td{padding:9px;border-bottom:1px solid #dce3ec;text-align:left}th{background:#eaf0f7}",
           ".ok{color:#087443}.bad{color:#b42318}.meta{background:white;padding:16px;border-radius:10px;overflow-wrap:anywhere}",
           "code{white-space:pre-wrap}.note{padding:12px;background:#fff4d6;border-radius:8px}",
           "</style></head><body><h1>Qwen4 Pro Benchmark Report</h1>",
           "<p class='note'><strong>Method:</strong> decode uses <code>llama-bench -d</code> to fill the stated depth before generation. Prefill is a separate <code>-p</code> test. These are not short-request allocation probes.</p>"]
    metadata = payload.get("metadata", {})
    doc.append("<div class='meta'><h2>Metadata</h2>")
    doc.append("<p><strong>Created:</strong> %s<br><strong>Model:</strong> %s<br><strong>Model set SHA-256:</strong> %s<br><strong>Runtime:</strong> %s</p>" % (
        html.escape(str(payload.get("created_at"))),
        html.escape(str(metadata.get("model", {}).get("entry_path"))),
        html.escape(str(metadata.get("model", {}).get("model_set_sha256", "not computed"))),
        html.escape(str(metadata.get("runtime_version"))),
    ))
    doc.append("<details><summary>Hardware and plan JSON</summary><pre>%s</pre></details></div>" % html.escape(json.dumps(metadata, indent=2)))
    doc.append("<h2>Runs</h2><table><thead><tr><th>Mode</th><th>Test</th><th>Total ctx</th><th>Depth / prompt</th><th>Generated</th><th>tok/s</th><th>Samples</th><th>Peak VRAM MiB</th><th>Peak RSS MiB</th><th>Status</th><th>Logs</th></tr></thead><tbody>")
    for row in rows:
        status_class = "ok" if row["status"] == "completed" else "bad"
        depth = row["n_depth"] if row["kind"] == "decode" else row["n_prompt"]
        source = next(item for item in payload["results"] if item["label"] == row["label"])
        doc.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td><strong>%s</strong></td><td>%s</td><td>%s</td><td>%s</td><td class='%s'>%s</td><td><a href='%s'>stderr</a></td></tr>" % (
            html.escape(MODE_LABELS.get(row["mode"], row["mode"])), row["kind"], row["total_context_tokens"],
            depth, row["n_gen"], row["avg_tok_s"], html.escape(str(row["samples_tok_s"])),
            row["peak_vram_mib"], row["peak_rss_mib"], status_class, row["status"],
            html.escape(source["stderr_log"], quote=True),
        ))
        if row["status"] != "completed":
            detail = source.get("backend_error") or source["stderr_tail"]
            doc.append("<tr><td colspan='11'><code>%s</code></td></tr>" % html.escape(detail))
    doc.append("</tbody></table><p>Generated locally by Qwen4 Pro Pack %s. No data was uploaded.</p></body></html>" % VERSION)
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(doc))
    return {"json": str(json_path), "csv": str(csv_path), "html": str(html_path)}


def diagnose_text(text):
    findings = []

    def add(pattern, title, fixes):
        if re.search(pattern, text, re.IGNORECASE):
            findings.append({"title": title, "fixes": fixes})

    add(r"cudaMalloc failed: out of memory|failed to allocate compute pp buffers", "CUDA VRAM exhaustion", [
        "Reduce GPU routed-expert layers by one in the static -ot plan.",
        "If prefill buffers fail, retry with -ub 256; this may reduce prefill speed.",
        "Lower context or KV precision after checking measured quality/speed trade-offs.",
        "Close other GPU applications and compare nvidia-smi free memory before restarting.",
    ])
    add(r"out of memory|OOM|swap", "Memory pressure or swap risk", [
        "Lower the backbone quant or context; keep --lazy-mode auto for Engram.",
        "Check both system RAM and VRAM. Disabling systemd-oomd does not remove kernel OOM protection.",
    ])
    add(r"unknown argument|unrecognized option|invalid argument", "Runtime flag mismatch", [
        "Record llama.cpp --version and verify the exact flag support in that binary.",
        "Server flags and llama-bench flags differ: this pack uses -ncmoe/-fitt for llama-bench.",
        "Use llama.cpp b12973 or newer for the Qwen4 Engram options used here.",
    ])
    add(r"missing model shard|not found|no such file|failed to open", "Missing model/runtime file", [
        "Verify every GGUF shard exists and the entry filename ends in 00001-of-NNNNN.",
        "Use an absolute model path and check read permissions; do not run from a different model directory.",
    ])
    add(r"failed to (load|initialize|create context)|tensor.*(missing|not found)", "Model/runtime incompatibility", [
        "Check that all shards come from the same quant and repository.",
        "Compare model SHA-256 values and the runtime commit with a known-good report.",
    ])
    if not findings:
        findings.append({"title": "No known signature matched", "fixes": [
            "Preserve the complete stderr log, runtime version, model hash, exact command, and free VRAM/RAM.",
            "Run the smallest 4K static smoke test before attempting 128K or alternate placement modes.",
        ]})
    return findings


def systemd_quote(value):
    value = str(value)
    if re.match(r"^[A-Za-z0-9_./:%=,-]+$", value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def generate_deploy(plan, args):
    if not args.llama_server or not args.model:
        raise ValueError("deploy requires --llama-server and --model")
    model = str(Path(args.model).resolve())
    binary = str(Path(args.llama_server).resolve())
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = server_command(plan, "static", binary, model, args.host, args.port)
    start_script = output / "start.sh"
    service = output / "qwen4.service"
    dockerfile = output / "Dockerfile"
    compose = output / "docker-compose.yml"
    readme = output / "README.md"
    targets = (start_script, service, dockerfile, compose, readme)
    for path in targets:
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))
    start_script.write_text("#!/bin/sh\nset -eu\nexec " + shlex.join(command) + "\n", encoding="utf-8")
    start_script.chmod(0o755)
    service.write_text("""[Unit]
Description=Qwen4 llama.cpp server (generated locally)
After=network.target

[Service]
Type=simple
WorkingDirectory=%s
ExecStart=/bin/sh %s
Restart=on-failure
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=default.target
""" % (systemd_quote(output), systemd_quote(start_script)), encoding="utf-8")
    dockerfile.write_text("""# Build template; validate it against your target runtime before production use.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential libcurl4-openssl-dev && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/ggml-org/llama.cpp.git /src && cd /src && git checkout 59b716523
RUN cmake -S /src -B /src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build /src/build --config Release --target llama-server -j
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends libcurl4 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/llama-server /usr/local/bin/llama-server
ENTRYPOINT ["/usr/local/bin/llama-server"]
""", encoding="utf-8")
    container_command = server_command(plan, "static", "/usr/local/bin/llama-server", "/models/" + Path(model).name, "0.0.0.0", args.port)
    compose.write_text("""services:
  qwen4:
    build: .
    restart: unless-stopped
    ports:
      - "127.0.0.1:%d:%d"
    volumes:
      - %s:/models:ro
    command: %s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
""" % (args.port, args.port, json.dumps(str(Path(model).parent)), json.dumps(container_command)), encoding="utf-8")
    readme.write_text("""# Generated Qwen4 deployment files

No service was installed automatically. Review all paths and flags first.

## Host / systemd user service

```sh
mkdir -p ~/.config/systemd/user
cp qwen4.service ~/.config/systemd/user/qwen4.service
systemctl --user daemon-reload
systemctl --user enable --now qwen4.service
systemctl --user status qwen4.service
```

`start.sh` binds to %s:%d by default. Keep it on loopback unless you separately configure authentication and network access.

## Container template

Requires Docker, NVIDIA Container Toolkit, network access for the source build, and validation of the pinned llama.cpp commit on your GPU. The generator did not build this image.

```sh
docker compose build
docker compose up -d
docker compose logs -f
```

Model files are mounted read-only. The container listens internally on 0.0.0.0, while the host port is published on 127.0.0.1 only.
""" % (args.host, args.port), encoding="utf-8")
    return {path.name: str(path) for path in targets}


def add_plan_arguments(parser):
    parser.add_argument("--vram", type=float)
    parser.add_argument("--ram", type=float)
    parser.add_argument("--quant")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), default="q8_0")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--os-vram", type=float, default=1.2)
    parser.add_argument("--os-ram", type=float, default=4.5)
    parser.add_argument("--fit-target", type=int, default=640)
    parser.add_argument(
        "--safety-margin", type=float, default=0.75,
        help="GiB of VRAM kept free beyond --os-vram for CUDA context, driver, "
             "compositor and batch scratch (default: 0.75; measured 14/41 at "
             "128K OOMs at batch 2048/512 on an 8 GB RTX 5060)",
    )


def command_probe(args):
    info = hardware_probe()
    if args.model:
        info["model"] = model_metadata(args.model, skip_hash=not args.hash)
    print(json.dumps(info, indent=2))
    return 0


def command_plan(args):
    plan = make_plan(args)
    commands = {mode: server_command(plan, mode) for mode in MODES if plan["gpu_base_fits"]}
    if args.json:
        print(json.dumps({"plan": plan, "commands": commands}, indent=2))
    else:
        print("Hardware: %s | %.2f GiB VRAM | %.2f GiB RAM" % (plan["hardware"]["gpu_name"], plan["vram_gb"], plan["ram_gb"]))
        print("Quant: %s | context: %d | KV: %s | GPU expert layers: %d/%d | threads: %d" % (
            plan["quant"]["name"], plan["ctx"], plan["kv"], plan["gpu_expert_layers"], plan["quant"]["n_layers"], plan["threads"],
        ))
        for mode, command in commands.items():
            print("\n[%s]\n%s" % (mode, shlex.join(command)))
    return 0


def command_diagnose(args):
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    findings = diagnose_text(text)
    print(json.dumps({"log": str(Path(args.log).resolve()), "findings": findings}, indent=2))
    return 0


def command_benchmark(args):
    if args.depth <= 0 or args.generation <= 0 or args.repetitions <= 0:
        raise ValueError("depth, generation, and repetitions must be positive")
    if not Path(args.llama_bench).is_file():
        raise ValueError("llama-bench not found: " + args.llama_bench)
    model_file_set(args.model)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "pro_results.json").exists():
        raise FileExistsError("Refusing to overwrite results in " + str(output))
    plan = make_plan(args, args.model)
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    if not modes or any(item not in MODES for item in modes):
        raise ValueError("--modes must be a comma-separated subset of " + ",".join(MODES))
    metadata = {
        "created_at": utc_now(),
        "pro_version": VERSION,
        "hardware": hardware_probe(),
        "plan": plan,
        "model": model_metadata(args.model, skip_hash=args.skip_hash),
        "runtime_version": run_text([args.llama_bench, "--version"]),
        "benchmark_defaults": {
            "depth": args.depth, "generation": args.generation,
            "repetitions": args.repetitions, "warmup": args.warmup,
            "batch": args.batch, "ubatch": args.ubatch,
        },
    }
    results = []
    for mode in modes:
        for kind in ("prefill", "decode"):
            label = "%s_%s_d%d_g%d" % (mode, kind, args.depth, args.generation if kind == "decode" else 0)
            command = benchmark_command(plan, args, mode, kind)
            print(">>> %s / %s" % (mode, kind), flush=True)
            result = run_one(command, output, label, args.timeout)
            result.update({"mode": mode, "kind": kind})
            backends = ((result.get("benchmark_records") or [{}])[0].get("backends") or "")
            result["backends"] = backends
            if (backends and not args.allow_cpu_fallback
                    and not backend_is_valid(backends, metadata["hardware"])):
                result["status"] = "failed"
                result["backend_error"] = (
                    "llama.cpp loaded only the CPU backend (%s) while a discrete GPU "
                    "is present. The benchmark would report CPU numbers. Install the "
                    "CUDA/ROCm runtime, or pass --allow-cpu-fallback if this is intentional."
                    % backends
                )
            results.append(result)
            print(json.dumps(flatten_result(result), indent=2), flush=True)
    payload = {"created_at": utc_now(), "results": results, "metadata": metadata}
    paths = write_reports(payload, output)
    print(json.dumps(paths, indent=2))
    return 0 if all(item["status"] == "completed" for item in results) else 1


def command_report(args):
    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    output = Path(args.output_dir) if args.output_dir else Path(args.results).resolve().parent
    print(json.dumps(write_reports(payload, output, force=args.force), indent=2))
    return 0


def command_serve(args):
    plan = make_plan(args, args.model)
    binary = args.llama_server
    resolved = shutil.which(binary)
    if resolved:
        binary = resolved
    elif not Path(binary).is_file():
        raise ValueError("llama-server not found: " + args.llama_server)
    command = server_command(
        plan, args.mode, binary=binary, model=args.model,
        host=args.host, port=args.port,
    )
    print(">>> " + shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    env = benchmark_env(command[0])
    if hasattr(os, "execvpe"):
        os.execvpe(command[0], command, env)
    else:
        os.execv(command[0], command)


def command_deploy(args):
    plan = make_plan(args, args.model)
    print(json.dumps(generate_deploy(plan, args), indent=2))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Qwen4 Local Benchmark Pro Pack")
    parser.add_argument("--version", action="version", version=VERSION)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="Inspect local hardware and optional model hashes")
    probe.add_argument("--model")
    probe.add_argument("--hash", action="store_true")
    probe.set_defaults(func=command_probe)
    plan = sub.add_parser("plan", help="Generate three llama-server placement commands")
    add_plan_arguments(plan)
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=command_plan)
    diagnose = sub.add_parser("diagnose", help="Diagnose common local llama.cpp errors")
    diagnose.add_argument("log")
    diagnose.set_defaults(func=command_diagnose)
    bench = sub.add_parser("bench", help="Run filled-context prefill/decode comparisons")
    add_plan_arguments(bench)
    bench.add_argument("--model", required=True)
    bench.add_argument("--llama-bench", required=True)
    bench.add_argument("--output-dir", required=True)
    bench.add_argument("--modes", default=",".join(MODES))
    bench.add_argument("--depth", type=int, default=4096)
    bench.add_argument("--generation", type=int, default=128)
    bench.add_argument("--repetitions", type=int, default=1)
    bench.add_argument("--warmup", action="store_true")
    bench.add_argument("--batch", type=int, default=2048)
    bench.add_argument("--ubatch", type=int, default=512)
    bench.add_argument("--timeout", type=int, default=900)
    bench.add_argument("--skip-hash", action="store_true")
    bench.add_argument("--allow-cpu-fallback", action="store_true",
                       help="Allow a CPU-only run even when a discrete GPU is detected")
    bench.set_defaults(func=command_benchmark)
    serve = sub.add_parser(
        "serve",
        help="Launch llama-server with a planned placement "
             "(use --mode fit --fit-target 256 for the aggressive profile)",
    )
    add_plan_arguments(serve)
    serve.add_argument("--model", required=True)
    serve.add_argument("--llama-server", required=True)
    serve.add_argument("--mode", choices=MODES, default="fit")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--dry-run", action="store_true")
    serve.set_defaults(func=command_serve)
    report = sub.add_parser("report", help="Regenerate CSV/HTML from a Pro JSON result")
    report.add_argument("results")
    report.add_argument("--output-dir")
    report.add_argument("--force", action="store_true")
    report.set_defaults(func=command_report)
    deploy = sub.add_parser("deploy", help="Generate host/container deployment files without installing them")
    add_plan_arguments(deploy)
    deploy.add_argument("--model", required=True)
    deploy.add_argument("--llama-server", required=True)
    deploy.add_argument("--output-dir", required=True)
    deploy.add_argument("--host", default="127.0.0.1")
    deploy.add_argument("--port", type=int, default=8080)
    deploy.set_defaults(func=command_deploy)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as error:
        parser.exit(2, "error: %s\n" % error)


if __name__ == "__main__":
    sys.exit(main())
