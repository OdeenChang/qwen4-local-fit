import test from "node:test";
import assert from "node:assert/strict";
import { evaluateConfig, getReserves } from "../app.js";
import { QUANTS } from "../data.js";

const baseState = {
  unified: false,
  vramGB: 8,
  ramGB: 16,
  gpuBW: 384,
  ramBW: 68,
  osReserveVal: "1.2",
  customVramReserveGB: 3,
  customRamReserveGB: 6,
  storageType: "nvme4",
  engramId: "bundled",
  ctx: 32768,
  kvType: "q8_0",
  offloadMode: "moe_ot",
  moeCacheMiB: 0,
  fitTargetMiB: 512,
  loadModeNone: true,
  engramSsd: true,
  vision: false,
  mtp: false
};

const testQuant = QUANTS.find((q) => q.id === "unsloth:UD-IQ2_XXS");
assert.ok(testQuant, "test quant must exist");

test("built-in reserve presets remain unchanged", () => {
  assert.deepEqual(getReserves("0.6"), { vram: 0.6, ram: 3.0 });
  assert.deepEqual(getReserves("1.2"), { vram: 1.2, ram: 4.5 });
  assert.deepEqual(getReserves("2.0"), { vram: 2.0, ram: 6.0 });
});

test("custom reserves support the requested 3 GB VRAM scenario", () => {
  assert.deepEqual(
    getReserves("custom", { customVramReserveGB: "3", customRamReserveGB: "7.5" }),
    { vram: 3, ram: 7.5 }
  );
});

test("custom reserve values flow through VRAM and RAM accounting", () => {
  const standard = evaluateConfig(baseState, testQuant);
  const custom = evaluateConfig({ ...baseState, osReserveVal: "custom" }, testQuant);

  assert.equal(custom.vramOs, 3);
  assert.equal(custom.ramOs, 6);
  assert.ok(Math.abs((custom.vramOs - standard.vramOs) - 1.8) < 1e-9);
  assert.ok(Math.abs((custom.ramOs - standard.ramOs) - 1.5) < 1e-9);
  // Static offload moves whole expert layers to CPU, so total VRAM need not rise.
  assert.ok(custom.vramModelUsed < standard.vramModelUsed);
  assert.ok(custom.cpuRouted > standard.cpuRouted);
  assert.ok(custom.vramUsed <= custom.vramTotal);
  assert.ok(custom.ramUsed > standard.ramUsed);
});

test("invalid or negative custom values cannot produce negative reserves", () => {
  assert.deepEqual(
    getReserves("custom", { customVramReserveGB: "-4", customRamReserveGB: "not-a-number" }),
    { vram: 0, ram: 0 }
  );
});

test("all quants produce finite accounting with custom reserves", () => {
  for (const quant of QUANTS) {
    const result = evaluateConfig({ ...baseState, osReserveVal: "custom" }, quant);
    for (const key of ["vramUsed", "ramUsed", "ssdUsed", "cacheGB", "totalDownloadGB"]) {
      assert.ok(Number.isFinite(result[key]), `${quant.id}: ${key} must be finite`);
      assert.ok(result[key] >= 0, `${quant.id}: ${key} must be non-negative`);
    }
  }
});

test("filled-context estimates track the measured RTX 5060 curve", () => {
  const measured = [
    { ctx: 4224, tokS: 42.8865 },
    { ctx: 32768, tokS: 36.465041 },
    { ctx: 65536, tokS: 26.16891 },
    { ctx: 131072, tokS: 19.443224 }
  ];
  for (const point of measured) {
    const result = evaluateConfig({ ...baseState, ctx: point.ctx }, testQuant);
    const relativeError = Math.abs(result.estTokS - point.tokS) / point.tokS;
    assert.ok(relativeError < 0.10, `${point.ctx}: estimate ${result.estTokS} vs measured ${point.tokS}`);
    assert.equal(result.speedBasis, "Filled-context calibrated");
  }
});

test("Q4 KV estimate includes the measured 64K dequantization penalty", () => {
  const q8 = evaluateConfig({ ...baseState, ctx: 65536, kvType: "q8_0" }, testQuant);
  const q4 = evaluateConfig({ ...baseState, ctx: 65536, kvType: "q4_0" }, testQuant);
  assert.ok(q4.estTokS < q8.estTokS);
  assert.ok(Math.abs(q4.estTokS - 15.135412) / 15.135412 < 0.05);
});

test("speed decreases beyond 128K and is explicitly labeled extrapolated", () => {
  const depths = [131072, 262144, 524288, 1048576];
  const results = depths.map((ctx) => evaluateConfig({ ...baseState, ctx }, testQuant));
  for (let i = 1; i < results.length; i++) {
    assert.ok(results[i].estTokS < results[i - 1].estTokS);
  }
  for (const result of results.slice(1)) {
    assert.equal(result.speedBasis, ">128K extrapolation");
  }
});
