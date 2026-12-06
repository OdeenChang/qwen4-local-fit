import { QWEN4_ARCH, ENGRAM_OPTIONS, HARDWARE_PRESETS, QUANTS, REAL_BENCHMARKS } from "./data.js";
import { SITE_CONFIG } from "./config.js";

const $ = (id) => document.getElementById(id);

// GoatCounter event helper. Pageviews are already counted by count.js;
// these named events make the funnel measurable without cookies.
function trackEvent(name, title) {
  try {
    if (window.goatcounter && typeof window.goatcounter.count === "function") {
      window.goatcounter.count({ path: name, title: title || name, event: true });
    }
  } catch (_) {
    // Analytics must never break the calculator.
  }
}

// Build exact POSIX ERE regex matching integer range [start, end] (0 <= start <= end <= 49)
export function buildLayerRangeRegex(start, end) {
  if (start > end) return "";
  const parts = [];
  for (let tens = Math.floor(start / 10); tens <= Math.floor(end / 10); tens++) {
    const lo = tens === Math.floor(start / 10) ? start % 10 : 0;
    const hi = tens === Math.floor(end / 10) ? end % 10 : 9;
    const prefix = tens === 0 ? "" : String(tens);
    if (lo === hi) {
      parts.push(`${prefix}${lo}`);
    } else if (lo === 0 && hi === 9 && tens > 0) {
      parts.push(`${prefix}[0-9]`);
    } else {
      parts.push(`${prefix}[${lo}-${hi}]`);
    }
  }
  return parts.length === 1 ? parts[0] : `(${parts.join("|")})`;
}

export function getReserves(vramResVal, state = {}) {
  if (vramResVal === "custom") {
    const nonNegative = (value) => {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? Math.max(0, parsed) : 0;
    };
    return {
      vram: nonNegative(state.customVramReserveGB),
      ram: nonNegative(state.customRamReserveGB)
    };
  }
  const v = parseFloat(vramResVal);
  if (v <= 0.7) return { vram: 0.6, ram: 3.0 };
  if (v <= 1.3) return { vram: 1.2, ram: 4.5 };
  return { vram: 2.0, ram: 6.0 };
}

export const DECODE_CALIBRATION = {
  // Total filled context (including 128 generated tokens), measured with
  // llama-bench -d on RTX 5060 Laptop + i7-14650HX, 13/41 MoE layers on GPU,
  // UD-IQ2_XXS, Q8_0 KV, 12 threads, one cold run without warmup.
  points: [
    { ctx: 4224, tokS: 42.8865 },
    { ctx: 32768, tokS: 36.465041 },
    { ctx: 65536, tokS: 26.16891 },
    { ctx: 131072, tokS: 19.443224 }
  ],
  // Conservative joint fit for the existing bandwidth/offload model at the
  // measured depths. Other GPUs and quants remain estimates, not measurements.
  discreteScale: 0.69,
  // At filled 64K, Q4_0 KV measured 15.135412 vs Q8_0 26.16891 tok/s.
  q4At64kTokS: 15.135412
};

export function getContextDecodeFactor(ctx, kvType = "q8_0") {
  const points = DECODE_CALIBRATION.points;
  const first = points[0];
  const last = points[points.length - 1];
  const firstMs = 1000 / first.tokS;
  const safeCtx = Number.isFinite(ctx) ? Math.max(1, ctx) : last.ctx;
  let referenceMs;

  if (safeCtx <= first.ctx) {
    referenceMs = firstMs;
  } else if (safeCtx >= last.ctx) {
    const previous = points[points.length - 2];
    const slopeMsPerToken = ((1000 / last.tokS) - (1000 / previous.tokS)) / (last.ctx - previous.ctx);
    referenceMs = (1000 / last.tokS) + (safeCtx - last.ctx) * slopeMsPerToken;
  } else {
    for (let i = 1; i < points.length; i++) {
      const right = points[i];
      if (safeCtx <= right.ctx) {
        const left = points[i - 1];
        const fraction = (safeCtx - left.ctx) / (right.ctx - left.ctx);
        referenceMs = (1000 / left.tokS) + fraction * ((1000 / right.tokS) - (1000 / left.tokS));
        break;
      }
    }
  }

  // Q4's slower dequantization affected the context-dependent portion in the
  // 64K A/B run. Scale that overhead rather than penalizing short contexts.
  if (kvType === "q4_0") {
    const q8At64kMs = 1000 / points[2].tokS;
    const q4At64kMs = 1000 / DECODE_CALIBRATION.q4At64kTokS;
    const q4AttentionScale = (q4At64kMs - firstMs) / (q8At64kMs - firstMs);
    referenceMs = firstMs + (referenceMs - firstMs) * q4AttentionScale;
  }

  return Math.max(0.01, Math.min(1, firstMs / referenceMs));
}

function getSpeedBasis(ctx, kvType) {
  if (ctx > 131072) return ">128K extrapolation";
  return kvType === "q8_0" ? "Filled-context calibrated" : "Filled-context estimate";
}

function getSelectedEngram(quant, engramId) {
  if (engramId === "bundled") {
    return { type: quant.engramType, gb: quant.engramGB, custom: false, file: null };
  }
  const opt = ENGRAM_OPTIONS.find((e) => e.id === engramId);
  return { type: opt.id, gb: opt.gb, custom: true, file: opt.file };
}

export function evaluateConfig(state, quant) {
  const {
    unified, vramGB, ramGB, osReserveVal, storageType, ctx, kvType, offloadMode,
    engramId, engramSsd, vision, mtp, moeCacheMiB = 0, fitTargetMiB = 512
  } = state;
  const reserves = getReserves(osReserveVal, state);
  const engram = getSelectedEngram(quant, engramId);

  // Hybrid Attention KV + Gated DeltaNet SSM state
  const kvGB = (ctx * QWEN4_ARCH.kvBytesPerTok[kvType]) / 1e9;
  const ssmGB = QWEN4_ARCH.recurrentStateMBPerSlot / 1000;
  const cacheGB = kvGB + ssmGB;

  // Equivalent 40-layer dense GQA KV for comparison
  const denseBpe = kvType === "f16" ? 2 : kvType === "q8_0" ? 34 / 32 : 18 / 32;
  const denseEquivKvGB = (ctx * 40 * 2 * 2 * 256 * denseBpe) / 1e9;

  // Compute buffer & optional modules
  const computeBufGB = ctx <= 32768 ? 0.55 : ctx <= 131072 ? 0.85 : ctx <= 262144 ? 1.15 : 1.65;
  const visionGB = vision ? QWEN4_ARCH.mmprojGB : 0;
  const extraMtpGB = mtp && !quant.hasMtpBuiltIn ? QWEN4_ARCH.externalMtpGB.Q4_K_M : 0;
  const extraGB = computeBufGB + visionGB + extraMtpGB;

  const nonExpTotal = quant.embdOutGB + quant.nonExpGB;
  const nLayers = quant.nLayers;

  let gpuNonExp = 0, gpuRouted = 0, gpuCache = 0, gpuExtra = 0;
  let cpuNonExp = 0, cpuRouted = 0, cpuCache = 0, cpuExtra = 0, cpuEngram = 0;
  let ssdEngram = engramSsd ? engram.gb : 0;
  let gpuRoutedLayers = 0;
  let gpuFullLayers = 0;
  let otFlag = "";
  let nglFlag = 99;
  let effectiveMoeCacheMiB = 0;
  let useFitMode = false;

  const engramRamHotCache = engramSsd ? 0.35 : 0;

  if (unified) {
    // Apple Silicon / Unified pool
    const wiredLimit = ramGB * 0.78;
    gpuNonExp = nonExpTotal;
    gpuRouted = quant.routedExpsGB;
    gpuCache = cacheGB;
    gpuExtra = extraGB;
    cpuEngram = engramSsd ? engramRamHotCache : engram.gb;
    gpuRoutedLayers = nLayers;
    gpuFullLayers = nLayers;
    nglFlag = 99;
    if (!engramSsd) otFlag = "";
    const totalUsed = gpuNonExp + gpuRouted + gpuCache + gpuExtra + cpuEngram;
    const ramBudget = ramGB - (osReserveVal === "custom" ? reserves.ram : 2.0);
    const headroom = Math.min(wiredLimit, ramBudget) - totalUsed;

    const ramBW = state.gpuBW || 400;
    const activeBytesGB = (quant.nonExpGB + 0.32) + quant.routedExpsGB * (8 / 256) * 1.35 + 0.08;
    const ssdPenaltyMs = engramSsd ? (storageType === "nvme4" ? 2.5 : storageType === "nvme3" ? 5 : 18) : 0;
    const msPerTok = (activeBytesGB / ramBW) * 1000 * 1.45 + ssdPenaltyMs;
    const contextFactor = getContextDecodeFactor(ctx, kvType);
    const estTokS = Math.max(0.5, (1000 / msPerTok) * contextFactor) * (mtp ? 1.45 : 1.0);
    const speedBasis = getSpeedBasis(ctx, kvType);

    let status = "ok", label = "FITS (UNIFIED)", desc = "";
    if (totalUsed > ramBudget) {
      status = "oom"; label = "OOM";
      desc = `Requires ${totalUsed.toFixed(1)} GB resident memory, exceeding the ${Math.max(0, ramBudget).toFixed(1)} GB available after the unified memory reserve. Pick a smaller quant or enable Engram SSD lazy-load.`;
    } else if (headroom < 0) {
      status = "tight"; label = "TIGHT (SWAP RISK)";
      desc = `Uses ${totalUsed.toFixed(1)} GB against ~${wiredLimit.toFixed(1)} GB macOS wired GPU ceiling. Raise wired limit or drop 1 quant step.`;
    } else {
      status = "ok"; label = "OPTIMAL FIT";
      desc = `Full model resident in unified memory with ${headroom.toFixed(1)} GB headroom. Engram (${engram.gb.toFixed(1)} GB) streams lazily from NVMe.`;
    }

    return {
      unified: true, status, label, desc,
      vramTotal: wiredLimit, vramUsed: totalUsed, vramOs: 0,
      ramTotal: ramGB, ramUsed: totalUsed + reserves.ram, ramOs: reserves.ram,
      ssdUsed: ssdEngram,
      gpuNonExp, gpuRouted, gpuCache, gpuExtra,
      cpuNonExp: 0, cpuRouted: 0, cpuCache: 0, cpuExtra: 0, cpuEngram,
      cacheGB, kvGB, ssmGB, denseEquivKvGB, engram,
      gpuRoutedLayers, nLayers, nglFlag, otFlag, effectiveMoeCacheMiB: 0, useFitMode: false, estTokS, contextFactor, speedBasis,
      totalDownloadGB: quant.backboneGB + engram.gb + visionGB + extraMtpGB
    };
  }

  // Discrete GPU + System RAM + NVMe SSD
  const usableVram = Math.max(0, vramGB - reserves.vram);
  const usableRam = Math.max(0, ramGB - reserves.ram);

  if (usableVram === 0) {
    // CPU-Only
    cpuNonExp = nonExpTotal;
    cpuRouted = quant.routedExpsGB;
    cpuCache = cacheGB;
    cpuExtra = extraGB;
    cpuEngram = engramSsd ? engramRamHotCache : engram.gb;
    nglFlag = 0;
    gpuRoutedLayers = 0;
  } else if (offloadMode === "moe_cache" || offloadMode === "fit_auto") {
    // moe_cache: explicit -ngl 99 --cpu-moe --fit off --moe-cache-mib M (ZERO conflict with --fit on!)
    // fit_auto:  --fit on --fit-target N with conservative --moe-cache-mib (auto capped at 2048 MiB)
    const baseGpu = nonExpTotal + cacheGB + extraGB;
    const isFitAuto = (offloadMode === "fit_auto");
    const fitMarginGB = fitTargetMiB / 1024;
    if (usableVram >= baseGpu + quant.routedExpsGB) {
      // Full model fits 100% in VRAM — no MoE cache needed
      gpuNonExp = nonExpTotal;
      gpuRouted = quant.routedExpsGB;
      gpuCache = cacheGB;
      gpuExtra = extraGB;
      cpuRouted = 0;
      gpuRoutedLayers = nLayers;
      gpuFullLayers = nLayers;
      nglFlag = 99;
      useFitMode = isFitAuto;
      effectiveMoeCacheMiB = 0;
    } else if (usableVram >= baseGpu) {
      gpuNonExp = nonExpTotal;
      gpuCache = cacheGB;
      gpuExtra = extraGB;
      if (isFitAuto) {
        // --fit on packs static layers up to (usableVram - fitMargin), so keep --moe-cache-mib conservative (auto <= 2048 MiB)
        const availAfterFitGB = Math.max(0, usableVram - baseGpu - fitMarginGB);
        const autoCacheGB = Math.min(2.0, availAfterFitGB * 0.45);
        const autoMiB = Math.floor((autoCacheGB * 1024) / 256) * 256;
        effectiveMoeCacheMiB = moeCacheMiB > 0 ? moeCacheMiB : Math.max(0, autoMiB);
        const cacheGBUsed = effectiveMoeCacheMiB / 1024;
        const staticFitGB = Math.max(0, Math.min(quant.routedExpsGB, availAfterFitGB - cacheGBUsed));
        gpuRouted = staticFitGB + cacheGBUsed;
        cpuRouted = Math.max(0, quant.routedExpsGB - staticFitGB);
        gpuRoutedLayers = Math.min(nLayers, Math.round((staticFitGB / Math.max(0.01, quant.routedExpsGB)) * nLayers));
        gpuFullLayers = nLayers;
        useFitMode = true;
        nglFlag = 99;
        otFlag = "";
      } else {
        // Pure Dynamic MoE Cache: ALL routed experts on CPU (--cpu-moe --fit off), free VRAM -> --moe-cache-mib
        // Leave 0.75 GB allocator headroom and cap Auto at 4096 MiB to stay safe under Vulkan/RADV max buffer budgets
        const freeForCacheGB = Math.max(0, usableVram - baseGpu - 0.75);
        const autoMiB = Math.min(
          4096,
          Math.ceil(quant.routedExpsGB * 1024 / 256) * 256,
          Math.floor((freeForCacheGB * 1024) / 256) * 256
        );
        effectiveMoeCacheMiB = moeCacheMiB > 0 ? moeCacheMiB : Math.max(0, autoMiB);
        gpuRouted = effectiveMoeCacheMiB / 1024;
        cpuRouted = quant.routedExpsGB;
        gpuRoutedLayers = Math.min(nLayers, Math.round((gpuRouted / Math.max(0.01, quant.routedExpsGB)) * nLayers));
        gpuFullLayers = nLayers;
        useFitMode = false;
        nglFlag = 99;
        otFlag = "--cpu-moe";
      }
    } else {
      // Fallback: VRAM too small for all non-experts + KV
      const fixedGpu = quant.embdOutGB + extraGB;
      gpuCache = Math.min(cacheGB, Math.max(0, usableVram - fixedGpu));
      cpuCache = Math.max(0, cacheGB - gpuCache);
      let rem = Math.max(0, usableVram - fixedGpu - gpuCache);
      let kNonExp = 0, accNE = 0;
      for (let i = 0; i < nLayers; i++) {
        const s = quant.layerNonExpGB[i] || (quant.nonExpGB / nLayers);
        if (accNE + s <= rem) { accNE += s; kNonExp++; } else break;
      }
      gpuNonExp = Math.min(usableVram, quant.embdOutGB + accNE);
      cpuNonExp = Math.max(0, nonExpTotal - gpuNonExp);
      gpuExtra = Math.min(extraGB, Math.max(0, usableVram - gpuNonExp - gpuCache));
      cpuExtra = Math.max(0, extraGB - gpuExtra);
      cpuRouted = quant.routedExpsGB;
      gpuRoutedLayers = 0;
      gpuFullLayers = kNonExp;
      useFitMode = isFitAuto;
      nglFlag = kNonExp;
      otFlag = isFitAuto ? "" : "--cpu-moe";
      effectiveMoeCacheMiB = 0;
    }
    cpuEngram = engramSsd ? engramRamHotCache : engram.gb;
  } else if (offloadMode === "moe_ot") {
    const baseGpu = nonExpTotal + cacheGB + extraGB;
    if (usableVram >= baseGpu) {
      // All non-expert layers + KV + compute fit in VRAM! Pack routed experts greedily
      gpuNonExp = nonExpTotal;
      gpuCache = cacheGB;
      gpuExtra = extraGB;
      let remVram = usableVram - baseGpu;
      let accGpuRouted = 0;
      let k = 0;
      for (let i = 0; i < nLayers; i++) {
        const lSize = quant.layerRoutedGB[i] || (quant.routedExpsGB / nLayers);
        if (accGpuRouted + lSize <= remVram) {
          accGpuRouted += lSize;
          k++;
        } else {
          break;
        }
      }
      gpuRouted = accGpuRouted;
      cpuRouted = Math.max(0, quant.routedExpsGB - accGpuRouted);
      gpuRoutedLayers = k;
      gpuFullLayers = nLayers;
      nglFlag = 99;
      if (k === 0) {
        otFlag = `-ot "\\.ffn_.*_exps\\.=CPU"`;
      } else if (k < nLayers) {
        const re = buildLayerRangeRegex(k, nLayers - 1);
        otFlag = `-ot "blk\\.${re}\\.ffn_.*_exps\\.=CPU"`;
      } else {
        otFlag = "";
      }
    } else {
      // Even non-expert + KV doesn't fit in VRAM (e.g. 4GB GPU or 512K context on 8GB)
      // Fallback to partial -ngl with all routed experts on CPU
      const fixedGpu = quant.embdOutGB + extraGB;
      gpuCache = Math.min(cacheGB, Math.max(0, usableVram - fixedGpu));
      cpuCache = Math.max(0, cacheGB - gpuCache);
      let rem = Math.max(0, usableVram - fixedGpu - gpuCache);
      let kNonExp = 0;
      let accNE = 0;
      for (let i = 0; i < nLayers; i++) {
        const s = quant.layerNonExpGB[i] || (quant.nonExpGB / nLayers);
        if (accNE + s <= rem) { accNE += s; kNonExp++; } else break;
      }
      gpuNonExp = Math.min(usableVram, quant.embdOutGB + accNE);
      cpuNonExp = Math.max(0, nonExpTotal - gpuNonExp);
      gpuExtra = Math.min(extraGB, Math.max(0, usableVram - gpuNonExp - gpuCache));
      cpuExtra = Math.max(0, extraGB - gpuExtra);
      cpuRouted = quant.routedExpsGB;
      gpuRoutedLayers = 0;
      gpuFullLayers = kNonExp;
      nglFlag = kNonExp;
      otFlag = `-ot "\\.ffn_.*_exps\\.=CPU"`;
    }
    cpuEngram = engramSsd ? engramRamHotCache : engram.gb;
  } else {
    // Naive -ngl layer-by-layer split
    const baseGpu = quant.embdOutGB + cacheGB + extraGB;
    if (usableVram >= baseGpu) {
      gpuCache = cacheGB;
      gpuExtra = extraGB;
      let rem = usableVram - baseGpu;
      let accNE = quant.embdOutGB;
      let accR = 0;
      let k = 0;
      for (let i = 0; i < nLayers; i++) {
        const lne = quant.layerNonExpGB[i] || (quant.nonExpGB / nLayers);
        const lr = quant.layerRoutedGB[i] || (quant.routedExpsGB / nLayers);
        if (lne + lr <= rem) {
          rem -= (lne + lr);
          accNE += lne;
          accR += lr;
          k++;
        } else break;
      }
      gpuNonExp = accNE;
      gpuRouted = accR;
      cpuNonExp = Math.max(0, nonExpTotal - accNE);
      cpuRouted = Math.max(0, quant.routedExpsGB - accR);
      gpuRoutedLayers = k;
      gpuFullLayers = k;
      nglFlag = k;
      otFlag = "";
    } else {
      cpuNonExp = nonExpTotal;
      cpuRouted = quant.routedExpsGB;
      cpuCache = cacheGB;
      cpuExtra = extraGB;
      nglFlag = 0;
      gpuRoutedLayers = 0;
    }
    cpuEngram = engramSsd ? engramRamHotCache : engram.gb;
  }

  const vramModelUsed = gpuNonExp + gpuRouted + gpuCache + gpuExtra;
  const vramTotalUsed = vramModelUsed + (vramGB > 0 ? reserves.vram : 0);
  const ramModelUsed = cpuNonExp + cpuRouted + cpuCache + cpuExtra + cpuEngram;
  const ramTotalUsed = ramModelUsed + reserves.ram;

  // Bandwidth/offload model corrected against actual filled-context runs.
  // The old calibration used 163-token prompts and substantially overestimated
  // long-context decode. Apply the measured 4K-128K decay after placement costs.
  const gpuBW = state.gpuBW || (vramGB >= 32 ? 1500 : vramGB >= 24 ? 950 : vramGB >= 16 ? 640 : vramGB >= 12 ? 450 : 360);
  const ramBW = state.ramBW || (ramGB >= 64 ? 80 : 65);
  let effectiveCpuRouted = cpuRouted;
  let effectiveGpuRouted = gpuRouted;
  if ((offloadMode === "moe_cache" || offloadMode === "fit_auto") && effectiveMoeCacheMiB > 0 && cpuRouted > 0) {
    // Dynamic LRU GPU cache captures hot experts across CPU-resident layers (Zipf locality exponent ~0.68)
    const cacheFrac = Math.min(1, (effectiveMoeCacheMiB / 1024) / Math.max(0.01, cpuRouted));
    const hitRate = Math.min(0.92, Math.pow(cacheFrac, 0.68));
    const staticGpuRouted = Math.max(0, quant.routedExpsGB - cpuRouted);
    effectiveGpuRouted = staticGpuRouted + cpuRouted * hitRate;
    effectiveCpuRouted = cpuRouted * (1 - hitRate);
  }
  const gpuActiveGB = (gpuNonExp * 0.72) + (effectiveGpuRouted * (8 / 256) * 1.25) + (gpuCache > 0 ? 0.04 : 0);
  const cpuNonExpRead = cpuNonExp * 0.85;
  const cpuRoutedRead = effectiveCpuRouted * (8 / 256) * 1.55;
  const gpuMs = gpuBW > 0 && gpuActiveGB > 0 ? (gpuActiveGB / gpuBW) * 1000 * 1.35 : 0;
  // Non-expert attention/DeltaNet on CPU suffers heavy compute + memory penalty vs GPU;
  // sparse MoE routed experts on CPU with AVX2/REPACK stream efficiently (~45-55 GB/s effective)
  const cpuMs = ((cpuNonExpRead * 2.9 + cpuRoutedRead * 1.45) / ramBW) * 1000 + (cpuCache > 0 ? 4.0 : 0);
  const pciOverheadMs = (effectiveGpuRouted > 0 && effectiveCpuRouted > 0) ? 1.8 : 0;
  const ssdPenaltyMs = engramSsd ? (storageType === "nvme4" ? 1.8 : storageType === "nvme3" ? 4.5 : 18.0) : 0;
  const bandwidthTokS = 1000 / Math.max(4, gpuMs + cpuMs + pciOverheadMs + ssdPenaltyMs);
  const contextFactor = getContextDecodeFactor(ctx, kvType);
  let estTokS = bandwidthTokS * DECODE_CALIBRATION.discreteScale * contextFactor;
  const speedBasis = getSpeedBasis(ctx, kvType);
  if (mtp) estTokS *= (state.mtpDraftMax >= 3 && effectiveCpuRouted < 0.1) ? 1.45 : 1.35;

  // Verdict
  let status = "ok", label = "FULL GPU FIT", desc = "";
  const ramOverflow = ramTotalUsed - ramGB;
  const vramOverflow = vramGB > 0 ? vramTotalUsed - vramGB : 0;

  if (vramGB > 0 && reserves.vram > vramGB) {
    status = "oom"; label = "VRAM RESERVE EXCEEDS CAPACITY";
    desc = `The ${reserves.vram} GB reserve exceeds the ${vramGB} GB GPU capacity. Lower the VRAM reserve.`;
  } else if (ramOverflow > 0.5 || vramOverflow > 0.4) {
    status = "oom"; label = "OOM / SWAP THRASH";
    desc = ramOverflow > 0.5
      ? `Needs ${ramModelUsed.toFixed(1)} GB RAM (+${reserves.ram.toFixed(1)} GB OS = ${ramTotalUsed.toFixed(1)} GB > ${ramGB} GB). Lower quant or enable Engram SSD lazy-load.`
      : `Exceeds ${vramGB} GB VRAM budget. Lower --moe-cache-mib, context length, or switch quant.`;
  } else if (ramTotalUsed > ramGB - 1.2 || (vramGB > 0 && vramTotalUsed > vramGB - 0.35)) {
    status = "tight"; label = "TIGHT FIT (CLOSE APPS)";
    desc = offloadMode === "moe_cache"
      ? `Dynamic MoE GPU cache (${effectiveMoeCacheMiB} MiB) + ${ramModelUsed.toFixed(1)} GB in RAM. Close browser tabs or raise --fit-target to avoid swap thrashing.`
      : `Fits ${gpuRoutedLayers}/${nLayers} routed expert layers on GPU and ${ramModelUsed.toFixed(1)} GB in RAM. Close browser tabs to avoid swap thrashing.`;
  } else if (cpuRouted > 0.05 || cpuNonExp > 0.05) {
    status = "hybrid"; label = usableVram > 0 ? "HYBRID GPU + RAM + SSD" : "CPU + NVMe SSD";
    desc = usableVram > 0
      ? (offloadMode === "moe_cache"
          ? `All 40 attention/DeltaNet layers on GPU + ${effectiveMoeCacheMiB} MiB dynamic --moe-cache-mib LRU expert cache; ${cpuRouted.toFixed(1)} GB routed experts in RAM; ${engram.gb.toFixed(1)} GB Engram lazy-loaded on NVMe.`
          : `All 40 attention/DeltaNet layers + ${gpuRoutedLayers}/${nLayers} routed expert layers on GPU; ${cpuRouted.toFixed(1)} GB routed experts in RAM; ${engram.gb.toFixed(1)} GB Engram lazy-loaded on NVMe.`)
      : `CPU-only inference using ${ramModelUsed.toFixed(1)} GB RAM + ${engram.gb.toFixed(1)} GB Engram lazy-loaded on NVMe.`;
  } else {
    status = "ok"; label = "OPTIMAL FULL GPU";
    desc = `100% of backbone weights + Hybrid KV Cache resident on GPU VRAM with ${(vramGB - vramTotalUsed).toFixed(1)} GB headroom.`;
  }

  return {
    unified: false, status, label, desc,
    vramTotal: vramGB, vramUsed: vramTotalUsed, vramModelUsed, vramOs: vramGB > 0 ? reserves.vram : 0,
    ramTotal: ramGB, ramUsed: ramTotalUsed, ramModelUsed, ramOs: reserves.ram,
    ssdUsed: ssdEngram,
    gpuNonExp, gpuRouted, gpuCache, gpuExtra,
    cpuNonExp, cpuRouted, cpuCache, cpuExtra, cpuEngram,
    cacheGB, kvGB, ssmGB, denseEquivKvGB, engram,
    gpuRoutedLayers, nLayers, nglFlag, otFlag, effectiveMoeCacheMiB, useFitMode, estTokS, contextFactor, speedBasis,
    totalDownloadGB: quant.backboneGB + engram.gb + visionGB + extraMtpGB
  };
}

function buildCommands(state, quant, res) {
  const isUnsloth = quant.source === "unsloth";
  const repo = isUnsloth ? "unsloth/Qwen4-35B-A3B-GGUF" : "ggml-org/Qwen4-35B-A3B-GGUF";
  const engram = res.engram;

  // 1. Download command
  let dlCmd = "";
  if (isUnsloth) {
    const inc = [`"${quant.name}/*"`];
    let exc = "";
    if (engram.custom) {
      inc.push(`"${engram.file}"`);
      exc = ` \\\n  --exclude "${quant.name}/*-00002-of-00002.gguf"`;
    }
    if (state.vision) inc.push(`"mmproj-BF16.gguf"`);
    dlCmd = `hf download ${repo} \\\n  --include ${inc.join(" ")}${exc} \\\n  --local-dir ./Qwen4-35B-A3B-GGUF`;
  } else {
    const inc = [`"Qwen4-35B-A3B-${quant.name}.gguf"`];
    if (state.vision) inc.push(`"mmproj-Qwen4-35B-A3B-BF16.gguf"`);
    if (state.mtp) inc.push(`"mtp-Qwen4-35B-A3B-Q4_K_M.gguf"`);
    dlCmd = `hf download ${repo} \\\n  --include ${inc.join(" ")} \\\n  --local-dir ./Qwen4-35B-A3B-GGUF`;
  }

  // 2. llama-server command
  const modelPath = isUnsloth
    ? `./Qwen4-35B-A3B-GGUF/${quant.name}/Qwen4-35B-A3B-${quant.name}-00001-of-00002.gguf`
    : `./Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-${quant.name}.gguf`;

  const lines = [`./llama-server \\`, `  -m ${modelPath} \\`];
  if (isUnsloth && engram.custom) {
    lines.push(`  --ple ./Qwen4-35B-A3B-GGUF/${engram.file} \\`);
  }
  if (state.vision) {
    const mm = isUnsloth ? "mmproj-BF16.gguf" : "mmproj-Qwen4-35B-A3B-BF16.gguf";
    lines.push(`  --mmproj ./Qwen4-35B-A3B-GGUF/${mm} \\`);
  }
  if (state.mtp) {
    if (!isUnsloth) lines.push(`  -md ./Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \\`);
    lines.push(`  --spec-type draft-mtp --spec-draft-n-max ${state.mtpDraftMax || 2} \\`);
  }
  if (res.useFitMode) {
    lines.push(`  --fit on --fit-target ${state.fitTargetMiB} -fa on --jinja \\`);
    if (res.effectiveMoeCacheMiB > 0) {
      lines.push(`  --moe-cache-mib ${res.effectiveMoeCacheMiB} \\`);
    }
  } else {
    lines.push(`  -ngl ${res.nglFlag} --fit off -fa on --jinja \\`);
    if (res.otFlag) {
      lines.push(`  ${res.otFlag} \\`);
    }
    if (res.effectiveMoeCacheMiB > 0) {
      lines.push(`  --moe-cache-mib ${res.effectiveMoeCacheMiB} \\`);
    }
  }
  const loadFlag = state.loadModeNone ? `--load-mode none ` : ``;
  if (state.engramSsd) {
    lines.push(`  ${loadFlag}--lazy-mode auto \\`);
  } else {
    lines.push(`  ${loadFlag}--lazy-mode off -ot per_layer_token_embd=CPU \\`);
  }
  lines.push(`  -c ${state.ctx} -ctk ${state.kvType} -ctv ${state.kvType} \\`);
  if (state.reasoningMode === "thinking") {
    lines.push(`  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \\`);
  } else {
    lines.push(`  --reasoning off --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5 \\`);
  }
  lines.push(`  --host 127.0.0.1 --port 8080`);

  return { dlCmd, serveCmd: lines.join("\n") };
}

function renderBar(containerEl, segments, totalCap) {
  containerEl.innerHTML = "";
  if (totalCap <= 0) {
    containerEl.innerHTML = `<div class="bar-seg seg-os" style="width:100%">No Discrete GPU</div>`;
    return;
  }
  const sum = segments.reduce((a, s) => a + s.gb, 0);
  const scale = Math.max(totalCap, sum);
  for (const s of segments) {
    if (s.gb <= 0.02) continue;
    const pct = (s.gb / scale) * 100;
    const div = document.createElement("div");
    div.className = `bar-seg ${s.cls}`;
    div.style.width = `${pct.toFixed(2)}%`;
    div.title = `${s.label}: ${s.gb.toFixed(2)} GB`;
    if (pct > 11) div.textContent = `${s.short} ${s.gb.toFixed(1)}G`;
    containerEl.appendChild(div);
  }
  if (sum > totalCap) {
    const ov = document.createElement("div");
    ov.className = "bar-seg seg-over";
    ov.style.position = "absolute";
    ov.style.right = "0";
    ov.style.padding = "0 6px";
    ov.textContent = `+${(sum - totalCap).toFixed(1)}G OVER`;
    containerEl.appendChild(ov);
  }
}

// App State
const state = {
  presetId: "rtx5060_8g_16g",
  unified: false,
  vramGB: 8,
  ramGB: 16,
  gpuBW: 384,
  ramBW: 68,
  osReserveVal: "1.2",
  customVramReserveGB: 3,
  customRamReserveGB: 6,
  storageType: "nvme4",
  quantId: "unsloth:UD-IQ2_XXS",
  engramId: "bundled",
  ctx: 32768,
  kvType: "q8_0",
  offloadMode: "moe_ot",
  moeCacheMiB: 0,
  fitTargetMiB: 512,
  loadModeNone: true,
  reasoningMode: "thinking",
  engramSsd: true,
  vision: false,
  mtp: false,
  mtpDraftMax: 2
};

function initUI() {
  $("githubLink").href = SITE_CONFIG.githubRepo;
  $("authorLink").href = SITE_CONFIG.authorUrl;
  $("authorLink").textContent = SITE_CONFIG.authorName;

  // Optional Support / Tip button
  if (SITE_CONFIG.support && SITE_CONFIG.support.enabled) {
    $("supportLink").href = SITE_CONFIG.support.url;
    $("supportLink").textContent = SITE_CONFIG.support.buttonText;
    $("supportLink").style.display = "inline-flex";
  } else if ($("supportLink")) {
    $("supportLink").style.display = "none";
  }

  // CLI Auto-Tuner Toolkit CTA
  if (SITE_CONFIG.toolkitCta && SITE_CONFIG.toolkitCta.enabled) {
    $("toolkitCard").style.display = "block";
    $("toolkitTitle").textContent = SITE_CONFIG.toolkitCta.title;
    $("toolkitSub").textContent = SITE_CONFIG.toolkitCta.subtitle;
    $("toolkitBtn").textContent = SITE_CONFIG.toolkitCta.buttonText;
    $("toolkitBtn").href = SITE_CONFIG.toolkitCta.url;
    $("toolkitBtn").addEventListener("click", () => trackEvent("kit-click", "Auto-Tuner Kit click"));
  }

  // Paid Benchmark Pro Pack CTA (only rendered when a live URL is configured)
  if (SITE_CONFIG.proPackCta && SITE_CONFIG.proPackCta.enabled && SITE_CONFIG.proPackCta.url) {
    $("proPackCard").style.display = "block";
    $("proPackTitle").textContent = SITE_CONFIG.proPackCta.title;
    $("proPackSub").textContent = SITE_CONFIG.proPackCta.subtitle;
    $("proPackBtn").textContent = SITE_CONFIG.proPackCta.buttonText;
    $("proPackBtn").href = SITE_CONFIG.proPackCta.url;
    $("proPackBtn").addEventListener("click", () => trackEvent("pro-click", "Pro Pack click"));
  }

  // Sticky result CTA: keeps the three money actions visible after the result
  const sticky = $("stickyCta");
  if (sticky) {
    const stickyCopy = $("stickyCopyBtn");
    stickyCopy.addEventListener("click", async () => {
      const text = $("cmdServe").textContent;
      try { await navigator.clipboard.writeText(text); } catch (_) { return; }
      trackEvent("sticky-copy", "Sticky: copy launch command");
      const orig = stickyCopy.textContent;
      stickyCopy.textContent = "Copied!";
      setTimeout(() => (stickyCopy.textContent = orig), 1400);
    });
    if (SITE_CONFIG.toolkitCta && SITE_CONFIG.toolkitCta.url) {
      $("stickyKitBtn").href = SITE_CONFIG.toolkitCta.url;
      $("stickyKitBtn").addEventListener("click", () => trackEvent("sticky-kit-click", "Sticky: free kit"));
    }
    if (SITE_CONFIG.proPackCta && SITE_CONFIG.proPackCta.enabled && SITE_CONFIG.proPackCta.url) {
      $("stickyProBtn").href = SITE_CONFIG.proPackCta.url;
      $("stickyProBtn").addEventListener("click", () => trackEvent("sticky-pro-click", "Sticky: Pro Pack"));
    } else {
      $("stickyProBtn").style.display = "none";
    }
    sticky.hidden = false;
    document.body.classList.add("has-sticky-cta");
  }

  // Click the command block itself to copy; manual selection is common.
  for (const id of ["cmdDownload", "cmdServe"]) {
    const pre = $(id);
    if (!pre) continue;
    pre.style.cursor = "pointer";
    pre.title = "Click to copy";
    pre.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(pre.textContent); } catch (_) { return; }
      trackEvent("copy-pre-" + id, "Click-to-copy: " + id);
      pre.classList.add("copied");
      setTimeout(() => pre.classList.remove("copied"), 900);
    });
  }

  // Optional zero-cookie GoatCounter analytics
  if (SITE_CONFIG.analytics && SITE_CONFIG.analytics.goatcounterCode) {
    const sc = document.createElement("script");
    sc.async = true;
    sc.dataset.goatcounter = `https://${SITE_CONFIG.analytics.goatcounterCode}.goatcounter.com/count`;
    sc.src = "https://gc.zgo.at/count.js";
    document.head.appendChild(sc);
  }

  // Populate Presets
  const pbar = $("presetsBar");
  for (const p of HARDWARE_PRESETS) {
    const btn = document.createElement("button");
    btn.className = "preset-chip" + (p.id === state.presetId ? " active" : "");
    btn.dataset.id = p.id;
    btn.innerHTML = p.name + (p.tag ? `<span class="tag">${p.tag}</span>` : "");
    btn.addEventListener("click", () => {
      state.presetId = p.id;
      state.unified = p.unified;
      state.vramGB = p.vramGB;
      state.ramGB = p.ramGB;
      state.gpuBW = p.gpuBW;
      state.ramBW = p.ramBW;
      syncControlsFromState();
      autoPickBestQuant();
    });
    pbar.appendChild(btn);
  }

  // Populate Quants
  const qsel = $("quantSelect");
  for (const q of QUANTS) {
    const opt = document.createElement("option");
    opt.value = q.id;
    opt.textContent = `${q.name} (${q.source}) — ${q.backboneGB.toFixed(1)} GB backbone`;
    qsel.appendChild(opt);
  }

  // Populate Engram Options
  const esel = $("engramSelect");
  for (const e of ENGRAM_OPTIONS) {
    const opt = document.createElement("option");
    opt.value = e.id;
    opt.textContent = e.label;
    esel.appendChild(opt);
  }

  // Affiliate / Cloud Grid
  const cgrid = $("cloudGrid");
  for (const key of Object.keys(SITE_CONFIG.affiliates)) {
    const c = SITE_CONFIG.affiliates[key];
    const a = document.createElement("a");
    a.className = "cloud-card";
    a.href = c.url;
    a.target = "_blank";
    a.rel = (c.affiliate === false ? "noopener noreferrer" : "sponsored noopener noreferrer");
    a.addEventListener("click", () => trackEvent("cloud-" + key, "Cloud outbound: " + c.name));
    a.innerHTML = `
      <div class="cloud-head"><span>${c.name}</span><span class="cloud-badge">${c.badge}</span></div>
      <p class="cloud-desc">${c.desc}</p>
    `;
    cgrid.appendChild(a);
  }

  // Real Benchmarks Table
  renderBenchmarks();

  // Wire listeners
  $("unifiedCheck").addEventListener("change", (e) => { state.unified = e.target.checked; state.presetId = ""; syncControlsFromState(); update(); });
  $("vramRange").addEventListener("input", (e) => { state.vramGB = +e.target.value; state.gpuBW = 0; state.presetId = ""; syncControlsFromState(); update(); });
  $("ramRange").addEventListener("input", (e) => { state.ramGB = +e.target.value; state.ramBW = 0; state.presetId = ""; syncControlsFromState(); update(); });
  $("osReserve").addEventListener("change", (e) => {
    state.osReserveVal = e.target.value;
    syncControlsFromState();
    update();
  });
  for (const [id, key] of [["customVramReserve", "customVramReserveGB"], ["customRamReserve", "customRamReserveGB"]]) {
    const input = $(id);
    input.addEventListener("input", () => {
      if (input.validity.valid && Number.isFinite(input.valueAsNumber)) {
        state[key] = input.valueAsNumber;
        state.presetId = "";
        update();
      }
    });
    input.addEventListener("blur", () => {
      if (!input.validity.valid || !Number.isFinite(input.valueAsNumber)) {
        input.value = state[key];
      }
    });
  }
  $("storageType").addEventListener("change", (e) => { state.storageType = e.target.value; update(); });
  $("quantSelect").addEventListener("change", (e) => { state.quantId = e.target.value; update(); });
  $("engramSelect").addEventListener("change", (e) => { state.engramId = e.target.value; update(); });
  $("ctxSelect").addEventListener("change", (e) => { state.ctx = +e.target.value; update(); });
  $("kvType").addEventListener("change", (e) => { state.kvType = e.target.value; update(); });
  $("offloadMode").addEventListener("change", (e) => { state.offloadMode = e.target.value; syncControlsFromState(); update(); });
  $("moeCacheRange").addEventListener("input", (e) => { state.moeCacheMiB = +e.target.value; syncControlsFromState(); update(); });
  $("fitTargetSelect").addEventListener("change", (e) => { state.fitTargetMiB = +e.target.value; update(); });
  $("loadModeNoneCheck").addEventListener("change", (e) => { state.loadModeNone = e.target.checked; update(); });
  $("reasoningMode").addEventListener("change", (e) => { state.reasoningMode = e.target.value; update(); });
  $("engramSsdCheck").addEventListener("change", (e) => { state.engramSsd = e.target.checked; update(); });
  $("visionCheck").addEventListener("change", (e) => { state.vision = e.target.checked; update(); });
  $("mtpCheck").addEventListener("change", (e) => { state.mtp = e.target.checked; syncControlsFromState(); update(); });
  $("mtpDraftSelect").addEventListener("change", (e) => { state.mtpDraftMax = +e.target.value; update(); });
  $("autoBestBtn").addEventListener("click", autoPickBestQuant);

  // Copy buttons
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = $(btn.dataset.copy).textContent;
      await navigator.clipboard.writeText(text);
      trackEvent("copy-" + btn.dataset.copy, "Copy: " + btn.dataset.copy);
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = orig), 1400);
    });
  });

  syncControlsFromState();
  update();
}

function syncControlsFromState() {
  $("unifiedCheck").checked = state.unified;
  $("vramRange").value = state.vramGB;
  $("ramRange").value = state.ramGB;
  $("vramVal").textContent = state.vramGB === 0 ? "0 GB (CPU)" : `${state.vramGB} GB`;
  $("ramVal").textContent = `${state.ramGB} GB`;
  $("ramLabel").textContent = state.unified ? "Unified Memory" : "System RAM";
  $("vramField").style.display = state.unified ? "none" : "block";
  const customReserve = state.osReserveVal === "custom";
  $("customReserveFields").hidden = !customReserve;
  $("customVramReserveField").hidden = state.unified || state.vramGB === 0;
  $("customRamReserveLabel").textContent = state.unified ? "Unified memory reserve (GB)" : "RAM reserve (GB)";
  $("customReserveHint").hidden = !customReserve;
  $("archModeBadge").textContent = state.unified ? "Unified Pool" : "Discrete 3-Tier";
  $("osReserve").value = state.osReserveVal;
  $("customVramReserve").value = state.customVramReserveGB;
  $("customRamReserve").value = state.customRamReserveGB;
  $("quantSelect").value = state.quantId;
  $("engramSelect").value = state.engramId;
  $("offloadMode").value = state.offloadMode;
  $("moeCacheRange").value = state.moeCacheMiB;
  const showCache = (!state.unified && (state.offloadMode === "moe_cache" || state.offloadMode === "fit_auto"));
  $("moeCacheControls").style.display = showCache ? "grid" : "none";
  $("fitTargetField").style.display = (state.offloadMode === "fit_auto") ? "block" : "none";
  $("loadModeNoneCheck").checked = state.loadModeNone;
  $("mtpDepthField").style.display = state.mtp ? "block" : "none";
  $("mtpDraftSelect").value = String(state.mtpDraftMax);

  document.querySelectorAll(".preset-chip").forEach((el) => {
    el.classList.toggle("active", el.dataset.id === state.presetId);
  });
}

function autoPickBestQuant() {
  // Prefer highest-backbone quant that fits with status "ok" or "hybrid" (fallback "tight")
  let bestOk = null, bestHybrid = null, bestTight = null;
  for (const q of QUANTS) {
    const r = evaluateConfig(state, q);
    if (r.status === "ok" && (!bestOk || q.backboneGB > bestOk.backboneGB)) bestOk = q;
    if (r.status === "hybrid" && (!bestHybrid || q.backboneGB > bestHybrid.backboneGB)) bestHybrid = q;
    if (r.status === "tight" && (!bestTight || q.backboneGB > bestTight.backboneGB)) bestTight = q;
  }
  const chosen = bestOk || bestHybrid || bestTight || QUANTS[0];
  state.quantId = chosen.id;
  syncControlsFromState();
  update();
}

let currentBenchFilter = "all";

function renderBenchmarks(filter = currentBenchFilter) {
  currentBenchFilter = filter;
  const b = REAL_BENCHMARKS;
  $("benchSummaryText").innerHTML =
    `Hardware: <strong>${b.hardware}</strong> · Runtime: <code>${b.llamaBuild}</code>. ` +
    (b.rows.length > 0
      ? `<code>llama.cpp</code> rows measure filled-context decode via <code>llama-bench -d</code> (separate <code>-p</code> prefill; telemetry: <code>nvidia-smi</code> + <code>/proc</code>). <code>Strata 0.1.75.1</code> rows are warm short-prompt runs (<code>163 in / 127 out</code>, <strong>not</strong> filled context) reporting Strata's logged VRAM/pinned-RAM expert pools.`
      : `Live RTX 5060 8GB + 14 GiB RAM + NVMe benchmark telemetry is being collected and will populate here.`);

  const filterBar = $("benchFilterBar");
  if (filterBar && !filterBar.dataset.wired) {
    filterBar.dataset.wired = "1";
    filterBar.querySelectorAll("[data-bench-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        filterBar.querySelectorAll("[data-bench-filter]").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        renderBenchmarks(btn.dataset.benchFilter);
      });
    });
  }

  const tbody = $("benchBody");
  tbody.innerHTML = "";
  if (b.rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center; padding:18px;">Run <code>bench/run_benchmarks.py</code> on RTX 5060 8GB to populate live verified rows.</td></tr>`;
    $("benchStatusPill").textContent = "Benchmark Ready";
    return;
  }
  $("benchStatusPill").textContent = "Verified Live (llama.cpp + Strata)";
  for (const row of b.rows) {
    const isStrata = row.config.toLowerCase().includes("strata");
    if (filter === "llama" && isStrata) continue;
    if (filter === "strata" && !isStrata) continue;
    const badge = isStrata
      ? `<span class="engine-badge strata">Strata · Short</span>`
      : `<span class="engine-badge llama">llama.cpp · Filled</span>`;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${badge}<strong>${row.config}</strong></td>
      <td class="mono">${row.quantOffload}</td>
      <td class="mono">${row.ctx}</td>
      <td class="mono">${row.peakVram}</td>
      <td class="mono">${row.peakRam}</td>
      <td class="mono">${row.prefillTokS}</td>
      <td class="mono" style="color:var(--green); font-weight:700;">${row.decodeTokS}</td>
      <td class="dim">${row.notes}</td>
    `;
    tbody.appendChild(tr);
  }
}

function update() {
  const quant = QUANTS.find((q) => q.id === state.quantId) || QUANTS[2];
  const res = evaluateConfig(state, quant);

  $("quantBbBadge").textContent = `${quant.backboneGB.toFixed(2)} GB`;
  $("engramBadge").textContent = `${res.engram.gb.toFixed(2)} GB (${res.engram.type})`;
  $("moeCacheVal").textContent = state.moeCacheMiB === 0
    ? (res.effectiveMoeCacheMiB > 0 ? `Auto (${res.effectiveMoeCacheMiB} MiB)` : "Auto (0 / Full GPU)")
    : `${state.moeCacheMiB} MiB`;
  $("strategyBadge").textContent = state.unified
    ? "Unified Memory"
    : (state.offloadMode === "moe_cache"
        ? (res.effectiveMoeCacheMiB > 0 ? `--cpu-moe --fit off --moe-cache-mib ${res.effectiveMoeCacheMiB}` : "--fit off (Full GPU)")
        : (state.offloadMode === "fit_auto"
            ? `--fit on (${state.fitTargetMiB} MiB) + cache ${res.effectiveMoeCacheMiB} MiB`
            : (state.offloadMode === "moe_ot" ? "Static MoE -ot (--fit off)" : "Naive -ngl")));

  // Verdict Banner
  const vb = $("verdictBanner");
  vb.className = `verdict ${res.status}`;
  $("verdictTitle").innerHTML = `${res.label} <span class="mono" style="font-size:13px; font-weight:600; opacity:0.85;">· ${quant.name}</span>`;
  $("verdictDesc").textContent = res.desc;

  // KPIs
  if (res.unified) {
    $("kpiVram").textContent = `${res.vramUsed.toFixed(1)} GB`;
    $("kpiVramSub").textContent = `of ~${res.vramTotal.toFixed(0)} GB wired pool`;
    $("kpiRam").textContent = `${res.ssdUsed.toFixed(1)} GB`;
    $("kpiRamSub").textContent = state.engramSsd ? "Engram lazy on NVMe" : "Engram pinned in RAM";
  } else {
    $("kpiVram").textContent = state.vramGB > 0 ? `${res.vramUsed.toFixed(1)} / ${state.vramGB} GB` : "CPU Only";
    $("kpiVramSub").textContent = state.vramGB > 0
      ? (state.offloadMode === "moe_cache" && res.effectiveMoeCacheMiB > 0
          ? `${res.effectiveMoeCacheMiB} MiB dynamic MoE GPU cache`
          : `${res.gpuRoutedLayers}/${res.nLayers} routed MoE layers on GPU`)
      : "0 GPU layers";
    $("kpiRam").textContent = `${res.ramUsed.toFixed(1)} / ${state.ramGB} GB`;
    $("kpiRamSub").textContent = `${res.ramModelUsed.toFixed(1)} GB model + ${res.ramOs.toFixed(1)} GB OS`;
  }

  $("kpiKv").textContent = res.cacheGB < 1 ? `${(res.cacheGB * 1024).toFixed(0)} MB` : `${res.cacheGB.toFixed(2)} GB`;
  $("kpiKvSub").textContent = `${(res.kvGB * 1024).toFixed(0)} MB QSA KV + ${QWEN4_ARCH.recurrentStateMBPerSlot} MB DeltaNet`;

  $("kpiSpeed").textContent = res.status === "oom" ? "OOM" : `~${res.estTokS.toFixed(1)} tok/s`;
  $("kpiSpeedSub").textContent = res.status === "oom" ? "Will crash or thrash swap" : `${res.speedBasis} · Download: ${res.totalDownloadGB.toFixed(1)} GB total`;

  // 3-Tier Memory Bars
  $("tierVramBlock").style.display = res.unified ? "none" : "block";
  $("tierRamName").textContent = res.unified ? "Tier 1+2 · Unified Memory Pool" : "Tier 2 · System RAM";
  $("placementSummary").textContent = `Non-Exp ${ (quant.embdOutGB + quant.nonExpGB).toFixed(2) }G · Routed ${ quant.routedExpsGB.toFixed(2) }G · Engram ${ res.engram.gb.toFixed(2) }G`;

  if (!res.unified) {
    $("tierVramText").textContent = state.vramGB > 0
      ? `${res.vramUsed.toFixed(2)} GB / ${state.vramGB} GB (Model ${res.vramModelUsed.toFixed(2)}G + OS ${res.vramOs.toFixed(1)}G)`
      : "No discrete GPU selected";
    renderBar($("tierVramBar"), [
      { label: "Non-Expert Backbone", short: "Attn", gb: res.gpuNonExp, cls: "seg-nonexp" },
      { label: state.offloadMode === "moe_cache" && res.effectiveMoeCacheMiB > 0 ? "Dynamic MoE GPU Cache" : "Routed MoE Experts", short: state.offloadMode === "moe_cache" && res.effectiveMoeCacheMiB > 0 ? "MoE$" : "MoE", gb: res.gpuRouted, cls: "seg-routed" },
      { label: "Hybrid KV + DeltaNet SSM", short: "KV", gb: res.gpuCache, cls: "seg-kv" },
      { label: "Compute / Vision / MTP", short: "Buf", gb: res.gpuExtra, cls: "seg-extra" },
      { label: "OS / Display Reserve", short: "OS", gb: res.vramOs, cls: "seg-os" },
    ], state.vramGB);

    $("tierRamText").textContent = `${res.ramUsed.toFixed(2)} GB / ${state.ramGB} GB (Model ${res.ramModelUsed.toFixed(2)}G + OS ${res.ramOs.toFixed(1)}G)`;
    renderBar($("tierRamBar"), [
      { label: "CPU Non-Expert", short: "Attn", gb: res.cpuNonExp, cls: "seg-nonexp" },
      { label: "CPU Routed MoE Experts", short: "MoE", gb: res.cpuRouted, cls: "seg-routed" },
      { label: "CPU KV Cache", short: "KV", gb: res.cpuCache, cls: "seg-kv" },
      { label: "CPU Extra", short: "Buf", gb: res.cpuExtra, cls: "seg-extra" },
      { label: state.engramSsd ? "Engram Hot Page Cache" : "Engram Pinned in RAM", short: "Eng", gb: res.cpuEngram, cls: "seg-engram" },
      { label: "OS Reserve", short: "OS", gb: res.ramOs, cls: "seg-os" },
    ], state.ramGB);
  } else {
    $("tierRamText").textContent = `${res.vramUsed.toFixed(2)} GB model / ~${res.vramTotal.toFixed(1)} GB wired ceiling (${state.ramGB} GB total)`;
    renderBar($("tierRamBar"), [
      { label: "Non-Expert Backbone", short: "Attn", gb: res.gpuNonExp, cls: "seg-nonexp" },
      { label: state.offloadMode === "moe_cache" && res.effectiveMoeCacheMiB > 0 ? "Dynamic MoE GPU Cache" : "Routed MoE Experts", short: state.offloadMode === "moe_cache" && res.effectiveMoeCacheMiB > 0 ? "MoE$" : "MoE", gb: res.gpuRouted, cls: "seg-routed" },
      { label: "Hybrid KV + DeltaNet SSM", short: "KV", gb: res.gpuCache, cls: "seg-kv" },
      { label: "Compute / Vision / MTP", short: "Buf", gb: res.gpuExtra, cls: "seg-extra" },
      { label: "Engram RAM", short: "Eng", gb: res.cpuEngram, cls: "seg-engram" },
      { label: "OS Reserve", short: "OS", gb: res.ramOs, cls: "seg-os" },
    ], state.ramGB);
  }

  $("tierSsdText").textContent = state.engramSsd
    ? `${res.ssdUsed.toFixed(2)} GB streamed on-demand via --lazy-mode auto (zero RAM bloat)`
    : `0 GB lazy-loaded (Engram pinned in RAM — uses +${res.engram.gb.toFixed(1)} GB RAM)`;
  renderBar($("tierSsdBar"), [
    { label: `Engram ${res.engram.type} on NVMe`, short: `Engram ${res.engram.type}`, gb: res.ssdUsed, cls: "seg-engram" }
  ], Math.max(42, res.ssdUsed));

  // Hybrid Attention Callout
  const savingsPct = ((1 - res.cacheGB / Math.max(res.denseEquivKvGB, 0.001)) * 100).toFixed(0);
  $("hybridCallout").innerHTML =
    `<strong>Why Qwen4 fits long context on tiny GPUs:</strong> At <strong>${(state.ctx/1024).toFixed(0)}K context (${state.kvType.toUpperCase()})</strong>, ` +
    `30 of 40 layers are <em>Gated DeltaNet</em> (fixed <strong>62.5 MB</strong> state, independent of length) and only 10 layers allocate KV cache (2 KV heads × 256 dim). ` +
    `Total cache is just <strong>${res.cacheGB < 1 ? (res.cacheGB*1024).toFixed(0) + " MB" : res.cacheGB.toFixed(2) + " GB"}</strong> — ` +
    `<strong>${savingsPct}% smaller</strong> than a standard 40-layer full-attention model (<strong>${res.denseEquivKvGB.toFixed(2)} GB</strong>).`;

  // Commands
  const cmds = buildCommands(state, quant, res);
  $("cmdDownload").textContent = cmds.dlCmd;
  $("cmdServe").textContent = cmds.serveCmd;
  $("cmdHint").innerHTML = state.offloadMode === "moe_ot"
    ? `<strong>Desktop UX tip:</strong> Explicit <code>-ot</code> + <code>--fit off</code> leaves fixed VRAM headroom for your OS compositor (Wayland/X11/WDDM), avoiding UI stutters seen with aggressive <code>--fit on</code>.`
    : (state.offloadMode === "moe_cache"
        ? `<strong>Zero double-allocation:</strong> Uses <code>--cpu-moe --fit off</code> so <code>--moe-cache-mib</code> never collides with <code>--fit on</code> VRAM packing (auto capped at 4096 MiB for Vulkan/RADV safety; slide higher if on CUDA).`
        : (state.offloadMode === "fit_auto"
            ? `<strong>Note on <code>--fit on</code>:</strong> Auto-fit packs VRAM up to <code>--fit-target</code>; keep <code>--moe-cache-mib</code> conservative (≤2048 MiB) on 16GB Vulkan GPUs, or switch to <strong>Static -ot</strong> for smoother desktop responsiveness.`
            : `Naive <code>-ngl</code> spills non-expert attention/DeltaNet layers to CPU — switch to <strong>Static -ot</strong> or <strong>Dynamic MoE Cache</strong> for 2–3× higher decode speed.`));

  // Contextual Strata tip for 6-16 GB discrete GPUs
  const strataTip = $("strataTipBox");
  if (strataTip) {
    strataTip.hidden = !(!state.unified && state.vramGB >= 6 && state.vramGB <= 16);
  }

  // Highlight cloud card if tight/oom/slow
  $("cloudTitle").textContent = (res.status === "oom" || res.estTokS < 12)
    ? "Hardware Tight? Run Full Q4_K_XL / Q8_0 at 85+ tok/s in the Cloud"
    : "Need 256K–1M Context or Multi-User Serving?";

  // Compatibility Matrix across all 21 quants
  const tbody = $("matrixBody");
  tbody.innerHTML = "";
  for (const q of QUANTS) {
    const r = evaluateConfig(state, q);
    const tr = document.createElement("tr");
    tr.className = "clickable" + (q.id === state.quantId ? " selected-row" : "");
    const stCls = r.status === "ok" ? "st-ok" : r.status === "hybrid" ? "st-hybrid" : r.status === "tight" ? "st-tight" : "st-oom";
    tr.innerHTML = `
      <td><strong>${q.name}</strong></td>
      <td class="muted">${q.source}</td>
      <td class="mono">${q.backboneGB.toFixed(2)} GB</td>
      <td class="mono dim">${(q.embdOutGB + q.nonExpGB).toFixed(2)} GB</td>
      <td class="mono dim">${q.routedExpsGB.toFixed(2)} GB</td>
      <td class="mono dim">${q.engramGB.toFixed(1)}G <span class="muted">${q.engramType}</span></td>
      <td class="mono">${r.unified ? "Unified" : `${r.gpuRoutedLayers}/${r.nLayers}`}</td>
      <td class="mono">${r.status === "oom" ? "—" : `~${r.estTokS.toFixed(1)} tok/s`}</td>
      <td><span class="status-tag ${stCls}">${r.label}</span></td>
    `;
    tr.addEventListener("click", () => {
      state.quantId = q.id;
      syncControlsFromState();
      update();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    tbody.appendChild(tr);
  }
}

if (typeof document !== "undefined") initUI();
