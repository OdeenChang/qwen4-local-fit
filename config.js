// Edit these URLs to plug in your own referral / affiliate / storefront links.
// Leave as-is for clean direct links until your affiliate accounts are approved.
export const SITE_CONFIG = {
  githubRepo: "https://github.com/OdeenChang/qwen4-local-fit",
  authorName: "Yuyang Zhang (OdeenChang)",
  authorUrl: "https://github.com/OdeenChang",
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
      url: "https://openrouter.ai/" // Replace with your OpenRouter link
    }
  },
  // Optional digital product / tip link (Gumroad / Lemon Squeezy / Ko-fi)
  toolkitCta: {
    enabled: true,
    title: "Qwen4 Low-VRAM Auto-Tuner & Benchmark Kit",
    subtitle: "Bash/Python scripts that probe your exact GPU/RAM/NVMe, auto-select optimal -ot expert split, and log tok/s + NVMe I/O.",
    buttonText: "Get Free / Pay-What-You-Want on GitHub",
    url: "https://github.com/OdeenChang/qwen4-local-fit"
  }
};
