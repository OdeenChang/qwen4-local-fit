import os, sys, time, urllib.request, ssl, concurrent.futures

ctx = ssl.create_default_context()

def download_parallel(url, dest, threads=6):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20, context=ctx) as r:
        total = int(r.headers["Content-Length"])
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        print(f"Already complete: {dest} ({total/1e9:.2f} GB)", flush=True)
        return
    part_dir = dest + ".parts"
    os.makedirs(part_dir, exist_ok=True)
    chunk_size = 64 * 1024 * 1024  # 64 MB chunks
    chunks = []
    for i, start in enumerate(range(0, total, chunk_size)):
        end = min(start + chunk_size - 1, total - 1)
        chunks.append((i, start, end))

    done_bytes = [0]
    t0 = time.time()

    def fetch_chunk(item):
        i, start, end = item
        pfile = os.path.join(part_dir, f"{i:05d}.part")
        expected = end - start + 1
        if os.path.exists(pfile) and os.path.getsize(pfile) == expected:
            done_bytes[0] += expected
            return
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
                    data = r.read()
                if len(data) != expected:
                    raise IOError(f"Short read {len(data)} != {expected}")
                tmp = pfile + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, pfile)
                done_bytes[0] += expected
                dt = max(time.time() - t0, 0.1)
                pct = done_bytes[0] / total * 100
                spd = done_bytes[0] / dt / 1e6
                if i % 4 == 0 or pct > 99:
                    print(f"[{os.path.basename(dest)}] {pct:5.1f}% ({done_bytes[0]/1e9:.2f}/{total/1e9:.2f} GB) @ {spd:.1f} MB/s", flush=True)
                return
            except Exception as e:
                print(f"Chunk {i} retry {attempt+1}: {e}", flush=True)
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Failed chunk {i}")

    print(f"Downloading {os.path.basename(dest)} ({total/1e9:.2f} GB) with {threads} threads...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(fetch_chunk, chunks))

    print(f"Assembling {dest}...", flush=True)
    with open(dest + ".tmp", "wb") as out:
        for i, _, _ in chunks:
            pfile = os.path.join(part_dir, f"{i:05d}.part")
            with open(pfile, "rb") as pf:
                while True:
                    b = pf.read(16 * 1024 * 1024)
                    if not b: break
                    out.write(b)
            os.remove(pfile)
    os.replace(dest + ".tmp", dest)
    os.rmdir(part_dir)
    print(f"DONE: {dest} ({total/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

base = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS"
out_dir = "/home/odeen/01-projects/qwen4-local-fit/bench/models"
download_parallel(f"{base}/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", f"{out_dir}/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", threads=6)
download_parallel(f"{base}/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", f"{out_dir}/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", threads=6)
