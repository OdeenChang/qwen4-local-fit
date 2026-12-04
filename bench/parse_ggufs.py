import urllib.request, struct, ssl, json, concurrent.futures

ctx = ssl.create_default_context()
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

def read_str(buf, pos):
    n = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
    return buf[pos:pos+n].decode("utf-8", "replace"), pos + n

def skip_val(buf, pos, vtype):
    sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    if vtype in sizes: return pos + sizes[vtype]
    if vtype == 8: _, pos = read_str(buf, pos); return pos
    if vtype == 9:
        atype = struct.unpack_from("<I", buf, pos)[0]; pos += 4
        cnt = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
        for _ in range(cnt): pos = skip_val(buf, pos, atype)
        return pos
    raise ValueError(f"Unknown vtype {vtype}")

QUANTS = [
    ("unsloth", "UD-IQ1_S",  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", "IQ4_NL", 11.52, "1.5-bit dynamic (extreme low-mem)"),
    ("unsloth", "UD-IQ1_M",  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf", "IQ4_NL", 11.52, "1.75-bit dynamic"),
    ("unsloth", "UD-IQ2_XXS","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "IQ4_NL", 11.52, "2.1-bit dynamic (8GB GPU + 16GB RAM sweet spot)"),
    ("unsloth", "UD-IQ2_XS", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", "IQ4_NL", 11.52, "2.3-bit dynamic"),
    ("unsloth", "UD-IQ2_S",  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf", "IQ4_NL", 11.52, "2.5-bit dynamic"),
    ("unsloth", "UD-IQ2_M",  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf", "IQ4_NL", 11.52, "2.7-bit dynamic"),
    ("unsloth", "UD-Q2_K_XL","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", "IQ4_NL", 11.52, "2-bit XL dynamic (16GB VRAM sweet spot)"),
    ("unsloth", "UD-IQ3_XXS","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "IQ4_NL", 11.52, "3.1-bit dynamic (18GB RAM / 12GB+24GB hybrid)"),
    ("unsloth", "UD-IQ3_S",  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", "IQ4_NL", 11.52, "3.4-bit dynamic"),
    ("unsloth", "UD-Q3_K_XL","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", "IQ4_NL", 11.52, "3-bit XL dynamic (24GB VRAM sweet spot)"),
    ("unsloth", "UD-IQ4_XS", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "IQ4_NL", 11.52, "4.2-bit dynamic"),
    ("unsloth", "UD-IQ4_NL", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf", "IQ4_NL", 11.52, "4.5-bit non-linear"),
    ("unsloth", "UD-Q4_K_S", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf", "IQ4_NL", 11.52, "4-bit small dynamic"),
    ("unsloth", "UD-Q4_K_M", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "IQ4_NL", 11.52, "4-bit medium dynamic (32GB RAM/VRAM)"),
    ("unsloth", "UD-Q4_K_XL","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "IQ4_NL", 11.52, "4-bit XL dynamic (high accuracy 32GB)"),
    ("unsloth", "UD-Q5_K_M", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf", "Q5_1", 15.36, "5-bit medium dynamic"),
    ("unsloth", "UD-Q6_K",   "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", "Q8_0", 21.76, "6-bit dynamic (48GB unified)"),
    ("unsloth", "UD-Q8_K_XL","https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", "Q8_0", 21.76, "8-bit near-lossless (64GB+)"),
    ("ggml-org","Q4_K_M",    "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf", "Q5_0", 14.08, "Official ggml imatrix Q4_K_M (KL 0.1252)"),
    ("ggml-org","Q6_K",      "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q6_K.gguf", "Q8_0", 21.76, "Official ggml Q6_K (KL 0.0479)"),
    ("ggml-org","Q8_0",      "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q8_0.gguf", "Q8_0", 21.76, "Official ggml Q8_0 (KL 0.0359)"),
]

def parse_one(item):
    src, name, url, eng_type, eng_gb, note = item
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-12582911"})
    with urllib.request.urlopen(req, timeout=30, context=ctx) as r:
        buf = r.read()
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    pos = 24
    for _ in range(n_kv):
        k, pos = read_str(buf, pos)
        vtype = struct.unpack_from("<I", buf, pos)[0]; pos += 4
        pos = skip_val(buf, pos, vtype)
    embd_out = non_exp = routed = shared = engram = 0
    layer_routed = {}
    layer_non_exp = {}
    for _ in range(n_tensors):
        tname, pos = read_str(buf, pos)
        ndims = struct.unpack_from("<I", buf, pos)[0]; pos += 4
        dims = struct.unpack_from(f"<{ndims}Q", buf, pos); pos += 8 * ndims
        ttype, offset = struct.unpack_from("<IQ", buf, pos); pos += 12
        ne = 1
        for d in dims: ne *= d
        _, bsz, bbytes = GGML_TYPES.get(ttype, ("UNK", 1, 2))
        nb = (ne // bsz) * bbytes
        if "per_layer_token_embd" in tname:
            engram += nb
        elif tname.startswith("token_embd") or tname.startswith("output"):
            embd_out += nb
        elif "_exps" in tname:
            routed += nb
            if tname.startswith("blk."):
                lid = int(tname.split(".")[1])
                layer_routed[lid] = layer_routed.get(lid, 0) + nb
        elif "_shexp" in tname:
            shared += nb
            if tname.startswith("blk."):
                lid = int(tname.split(".")[1])
                layer_non_exp[lid] = layer_non_exp.get(lid, 0) + nb
        elif tname.startswith("blk."):
            non_exp += nb
            lid = int(tname.split(".")[1])
            layer_non_exp[lid] = layer_non_exp.get(lid, 0) + nb
    has_mtp_layer = 40 in layer_routed
    max_l = max(layer_routed.keys()) + 1
    r_list = [round(layer_routed.get(i, 0) / 1e9, 4) for i in range(max_l)]
    ne_list = [round(layer_non_exp.get(i, 0) / 1e9, 4) for i in range(max_l)]
    return {
        "source": src,
        "id": f"{src}:{name}",
        "name": name,
        "note": note,
        "hasMtpBuiltIn": has_mtp_layer,
        "nLayers": max_l,
        "embdOutGB": round(embd_out / 1e9, 3),
        "nonExpGB": round((non_exp + shared) / 1e9, 3),
        "routedExpsGB": round(routed / 1e9, 3),
        "backboneGB": round((embd_out + non_exp + shared + routed) / 1e9, 3),
        "engramType": eng_type,
        "engramGB": round(engram / 1e9, 3) if engram > 0 else eng_gb,
        "layerRoutedGB": r_list,
        "layerNonExpGB": ne_list,
    }

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    res = list(ex.map(parse_one, QUANTS))

out_path = "/home/odeen/01-projects/qwen4-local-fit/bench/results/qwen4_gguf_exact.json"
with open(out_path, "w") as f:
    json.dump(res, f, indent=2)

for r in res:
    rid = r["id"]
    bb = r["backboneGB"]
    ne = r["embdOutGB"] + r["nonExpGB"]
    rt = r["routedExpsGB"]
    eg = r["engramGB"]
    et = r["engramType"]
    nl = r["nLayers"]
    print(f"{rid:22s} | bb={bb:6.2f}GB (nonExp={ne:4.2f} + routed={rt:5.2f}) | engram={eg:5.2f}GB ({et}) | L={nl}")
