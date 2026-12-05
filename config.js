// Edit these URLs to plug in your own referral / affiliate / storefront links.
// Leave as-is for clean direct links until your affiliate accounts are approved.
export const SITE_CONFIG = {
  githubRepo: "https://github.com/OdeenChang/qwen4-local-fit",
  authorName: "Yuyang Zhang (OdeenChang)",
  authorUrl: "https://github.com/OdeenChang",

  // Free privacy-friendly analytics (https://odeen.goatcounter.com/)
  analytics: {
    goatcounterCode: "odeen"
  },

  // Optional tip / support button (Ko-fi / Buy Me a Coffee / GitHub Sponsors)
  support: {
    enabled: true,
    buttonText: "☕ Support on Ko-fi",
    url: "https://ko-fi.com/odeenzhang"
  },

  // Cloud GPU & API referral links (shown contextually when local hardware is tight or slow)
  affiliates: {
    runpod: {
      name: "RunPod",
      badge: "~$0.34/hr RTX 4090",
      desc: "Run Qwen4-35B-A3B Q4_K_XL or Q6_K at 85+ tok/s with zero OOM",
      url: "https://www.runpod.io/", // Direct link — replace when a referral URL is approved
      affiliate: false
    },
    vastai: {
      name: "Vast.ai",
      badge: "~$0.22/hr Spot GPU",
      desc: "Lowest-cost 24GB/48GB cloud GPUs for 256K+ context",
      url: "https://cloud.vast.ai/?ref_id=895877",
      affiliate: true
    },
    openrouter: {
      name: "OpenRouter API",
      badge: "Pay-per-token",
      desc: "Instant Qwen4-35B-A3B API with 1M context, zero setup",
      url: "https://openrouter.ai/", // Direct link — no approved referral URL yet
      affiliate: false
    }
  },

  // Paid Benchmark Pro Pack (publish the Ko-fi product first, then enable).
  // Keep this disabled until the product URL is live — no dead CTA.
  proPackCta: {
    enabled: false,
    title: "Qwen4 Local Benchmark Pro Pack — $19 launch",
    subtitle: "Filled-context prefill/decode comparisons, peak VRAM/RSS telemetry, CSV + HTML reports, curated presets, and a one-command aggressive launcher. The free Auto-Tuner stays free.",
    buttonText: "Get the Pro Pack — $19",
    url: "" // Paste the Ko-fi product URL here, then set enabled: true
  },

  // Digital product / CLI Auto-Tuner Kit (Ko-fi Pay-What-You-Want $0+)
  toolkitCta: {
    enabled: true,
    title: "⚡ Qwen4-35B-A3B CLI Auto-Tuner Script (Free / Pay-What-You-Want)",
    subtitle: "Zero-dependency Python 3 script that auto-detects your NVIDIA/AMD/Apple GPU, usable RAM & threads, and prints all 3 tuned llama-server commands (-ot, --cpu-moe --moe-cache-mib, and --fit on).",
    buttonText: "Get Auto-Tuner Kit on Ko-fi ($0+)",
    url: "https://ko-fi.com/s/2b17a6f6aa"
  }
};
