// Edit these URLs to plug in your own referral / affiliate / storefront links.
// Leave as-is for clean direct links until your affiliate accounts are approved.
export const SITE_CONFIG = {
  githubRepo: "https://github.com/OdeenChang/qwen4-local-fit",
  authorName: "Yuyang Zhang (OdeenChang)",
  authorUrl: "https://github.com/OdeenChang",

  // Optional free privacy-friendly analytics (https://www.goatcounter.com/)
  // Set goatcounterCode to e.g. "qwen4fit" to enable zero-cookie pageview & click stats.
  analytics: {
    goatcounterCode: ""
  },

  // Optional tip / support button (Ko-fi / Buy Me a Coffee / GitHub Sponsors)
  support: {
    enabled: true,
    buttonText: "☕ Support This Tool",
    url: "https://github.com/OdeenChang/qwen4-local-fit" // Replace with your Ko-fi / GitHub Sponsors URL
  },

  // Cloud GPU & API referral links (shown contextually when local hardware is tight or slow)
  affiliates: {
    runpod: {
      name: "RunPod",
      badge: "~$0.34/hr RTX 4090",
      desc: "Run Qwen4-35B-A3B Q4_K_XL or Q6_K at 85+ tok/s with zero OOM",
      url: "https://www.runpod.io/" // Replace with your RunPod referral URL
    },
    vastai: {
      name: "Vast.ai",
      badge: "~$0.22/hr Spot GPU",
      desc: "Lowest-cost 24GB/48GB cloud GPUs for 256K+ context",
      url: "https://vast.ai/" // Replace with your Vast.ai referral URL
    },
    openrouter: {
      name: "OpenRouter API",
      badge: "Pay-per-token",
      desc: "Instant Qwen4-35B-A3B API with 1M context, zero setup",
      url: "https://openrouter.ai/" // Replace with your OpenRouter referral URL
    }
  },

  // Digital product / CLI Auto-Tuner Kit (GitHub raw download or Ko-fi / Gumroad PWYW $0+)
  toolkitCta: {
    enabled: true,
    title: "⚡ Qwen4-35B-A3B CLI Auto-Tuner Script (Free / Pay-What-You-Want)",
    subtitle: "Zero-dependency Python 3 script that auto-detects your NVIDIA/AMD/Apple GPU, usable RAM & threads, and prints all 3 tuned llama-server commands (-ot, --cpu-moe --moe-cache-mib, and --fit on).",
    buttonText: "Download Auto-Tuner Kit",
    url: "https://github.com/OdeenChang/qwen4-local-fit/blob/main/tools/qwen4_auto_tuner.py" // Replace with Ko-fi / Gumroad PWYW link once live
  }
};
