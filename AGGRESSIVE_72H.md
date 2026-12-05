# Qwen4 Local Fit — Aggressive 72H Revenue Sprint

> 日期：2026-12-05
> 目标：不是“再做一个 AI 副业点子”，而是把已经验证需求的 `qwen4-local-fit` 打成一个可重复的 **新模型首发流量 → 免费工具激活 → 数字产品 / 部署服务 / 云 GPU 返佣** 漏斗。

## 0. 已核对的真实起点

- 产品已上线：精确 GGUF 张量计算、三层显存规划、`llama.cpp` 命令生成、真实 RTX 5060 8GB 实测。
- 渠道已上线：GitHub Pages、Ko-fi 打赏与 `$0+` Auto-Tuner、Vast.ai 返佣、GoatCounter。
- GitHub 当前 **12 Stars**；Reddit 已有约 **4K views**；Ko-fi 公开页显示过 **14 sold**，但这不等于 14 笔付费，真实收入只认 Ko-fi / PayPal 后台。
- RunPod、OpenRouter 仍是普通占位链接，尚未形成返佣。
- Issue #1 曾提前关闭，但线上代码当时没有 Custom Reserve；本地补丁现已补齐并纳入本次发布，回归测试现共 8 项。
- 截至今天，Qwen 官方 HF 仍只有 **Qwen4-35B-A3B / FP8**；Unsloth 有 GGUF 与 MLX 4bit。**Qwen4-27B 尚无官方权重**，不得提前编造支持或跑分。

## 1. Aggressive 定位

### 不再只是

> Qwen4 VRAM Calculator

### 改成

> **The local deployment lab for awkward new LLM architectures — exact tensors, real consumer-hardware benchmarks, copy-paste runtime configs.**

中文意思：专门吃下“新架构刚发布、通用计算器全算错”的首发窗口。Qwen4 是第一个样板，不是产品边界。

### 三条收入线同时跑

1. **被动 / 半被动**：Pro 数字工具包、云 GPU 返佣、后续 SEO 长尾。
2. **主动但高客单**：远程部署诊断与调优，用服务快速拿到第一笔美元，同时发现下一版产品需求。
3. **长期资产**：真实 benchmark、硬件预设、Issue 口碑、搜索页面、GitHub 关注者。

## 2. 产品与价格阶梯

| 层级 | 产品 | 定价 | 作用 |
|---|---|---:|---|
| 免费入口 | Web Calculator + 当前 Auto-Tuner | `$0` | 获客、建立信任；不要把已经免费的东西突然收费 |
| 首发数字品 | **Qwen4 Local Benchmark Pro Pack** | 首发 `$19`，标准 `$29` | 本机探针、跨模式 benchmark、CSV/HTML 报告、已知好用预设、30 天更新 |
| 快速服务 | **48H Remote Config Fix** | `$99` | 一台机器、一个 runtime、日志诊断、最终命令、两轮修订；全程异步，不露脸 |
| 高价服务 | **Private Deployment Sprint** | `$499` 起 | 一台私有服务器、模型/运行时选型、成本与延迟对照、部署文档 |
| 场景返佣 | Vast.ai / RunPod / API | 按实际计划 | 只在本地 OOM、速度不足、长上下文或多用户场景出现 |

**重要：Pro Pack 必须先构建并实测，再上架。** Apache-2.0 源码仍可公开；卖的是打包、自动化、预设、报告和更新服务，不靠人为制造信息不对称。

### 首周激进目标（不是收入预测）

- `20` 份 Pro Pack × `$19` = `$380`
- `3` 个 Config Fix × `$99` = `$297`
- `1` 个 Deployment Sprint × `$499` = `$499`
- 合计目标 **$1,176 gross + 返佣**，未扣平台费、退款与税。

用真实订单每天更新公式，不把下载量或 Stars 当收入。

## 3. 0–24 小时：先堵住漏钱口，再制造一次有实质内容的更新

### P0A：信任与转化修复（立即）

- [x] 本地实现 Custom VRAM / RAM Reserve，支持 Issue #1 的 `3 GB VRAM` 场景。
- [x] 增加 5 个回归测试与浏览器初始渲染 smoke test。
- [x] 把页脚“zero tracking”改为如实披露 GoatCounter。
- [x] 发布后在 Issue #1 留实现说明（2026-12-05 已回复，功能已在线）；以后**先上线验证，再关闭 Issue**。
- [x] 给 `Copy command / Kit click / Cloud click` 分别建 GoatCounter 事件（`copy-cmdServe`、`kit-click`、`cloud-runpod` 等；Service click 等服务入口上线后再加）。
- [x] RunPod / OpenRouter 未拿到返佣链接前，明确标为普通链接（`affiliate: false`，不再带 `rel="sponsored"`）；Vast.ai 保持返佣标记。

### P0B：做真正能收 `$19` 的 Pro Pack（当天完成）

基于已有 `tools/qwen4_auto_tuner.py` 与 `bench/`，增加：

1. Linux / macOS / Windows 一键入口。
2. 自动运行 `-ot`、`--cpu-moe --moe-cache-mib`、`--fit on` 三组基准。
3. 输出硬件、模型哈希、上下文、实际输入/输出 token、显存/RAM、prefill/decode、错误日志。
4. 生成一个可分享的 HTML 报告与原始 CSV；短上下文探针不得标成“已填满 128K”。
5. 内置 RTX 5060、RX 6800 社区实测预设；社区数据明确署名并标 `community-reported`。
6. 用一台干净环境跑通 Quick Start，失败就修，不带病上架。

**2026-12-05 本地构建结果：** `pro/` 已完成 v1.1.0，9/9 单元测试通过，干净解压后 Quick Start 通过。三模式 smoke（static / cpu_moe / fit，4K 填充上下文，RTX 5060 8GB + 14GB RAM，`--os-vram 2.0`）6/6 全部 completed，backends 均为 CUDA：

| 模式 | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| static `-ot` | 598.27 | **40.35** | 6,545 | 10,127 |
| cpu_moe `-ncmoe` | 224.00 | 28.45 | 4,387 | 11,423 |
| fit `-fitt 640` | **734.54** | 36.35 | 7,123 | 12,021 |

并新增 GPU backend 校验：CUDA 构建缺少 `libcudart` 会静默退到 CPU，现在会自动加载同级 `cudart-*` 目录并在仅加载 CPU backend 时把结果标为 failed，避免把 CPU 数字当 GPU 实测发布。新增 `serve` 子命令（`--mode fit --fit-target 256` 即 aggressive 启动配置）与精确逐层切分（`layer_routed.json` + `--safety-margin 0.75`），避免生成实测会 OOM 的 14/41 @128K 配置。可售包：`/home/odeen/桌面/Qwen4_Benchmark_Pro_Pack_v1.1.0.zip`；已于 2026-12-05 上架 Ko-fi，$19（PWYW 关闭）：https://ko-fi.com/s/ba9ca16126 。

### P0C：服务入口直接挂在高意图时刻

当结果为 `OOM / TIGHT / <12 tok/s` 时，在云 GPU 卡旁增加：

> **Don’t want to spend the weekend tuning flags? Get a verified config for your machine in 48 hours — $99.**

按钮先指向 Ko-fi Commission / 服务商品；没有服务商品前不要放空链接。

## 4. 24–48 小时：把同一技术资产分发到五个渠道

原则：**每个渠道发布新信息，不复制粘贴刷屏，不多开小号，不自动群发。**

1. **GitHub Release**：`v2.3` 包含 Custom Reserve、Pro benchmark 入口、转化事件与修复说明。
2. **已有 HF Unsloth 讨论**：只发一次实质更新，感谢真实反馈，附新功能和一条可复现数据。
3. **Reddit r/LocalLLaMA**：满足 karma 与版规后发布；主图用“8GB + 14GiB RAM 的真实分层图”，正文先给数据，工具链接放后面。
4. **Show HN**：等有“可分享配置 / Pro 报告 / Mac 或新模型支持”中至少一个明显新增能力再发，避免把同一链接反复提交。
5. **一篇技术长文 + 一个不露脸视频**：主题是“为什么普通 VRAM 计算器会对 Qwen4 错 2–4 倍”；视频只录终端与图表，OBS 原画即可。

每天最低输出：**1 个可感知产品更新 + 1 条新实测 + 2 个有帮助的社区回复 + 1 个明确付费 CTA**。

## 5. 48–72 小时：抢第二张流量牌

### Mac MLX 单独做准

- 新建独立 MLX 页面或明确模式，不把 GGUF 的 `-ot` 公式硬套到 MLX。
- 输入统一内存、模型版本、上下文与 batch；输出下载、启动命令和 resident/wired limit 风险提示。
- 没有 Mac 真机的数据一律标 `estimated`，邀请用户提供日志换取 Pro Pack，而不是伪造实测。

### 新模型首发流水线

- 做一个只读 HF API watcher：检测 `Qwen/Qwen4-*`、Unsloth GGUF/MLX 新仓库并桌面通知。
- 把 `parse_ggufs.py` 改成模型配置驱动：仓库、quants、层类型、Engram、MTP、KV 公式都数据化。
- 官方 27B 一旦出现：先验证 config 与 GGUF header，再上线页面；没有权重就保持等待页，不抢虚假“已支持”标题。
- 每个新模型都沉淀到同一域名与仓库，形成 `Local Fit Hub`，而不是每回重开项目。

## 6. 数据看板与加码 / 砍方向规则

### 只追四个漏斗数字

`工具访客 → 命令复制/下载 → 付费页点击 → 实收订单`

Stars、Reddit views 和免费下载只是辅助指标。

### 每 24 小时做一次决定

| 数据表现 | 判断 | 下一步 |
|---|---|---|
| 工具访客 `<300` | 分发不足 | 换标题、首图、渠道和实测素材，不急着降价 |
| 有访客但复制/下载弱 | 工具没打中任务 | 改善预设、命令与结果可读性，暂停加渠道 |
| 付费页点击多、`0` 实收 | 报价或结算问题 | 改交付内容与价格锚点，问 5 个下载者，不盲目堆功能 |
| 服务咨询 `≥3` | 出现可产品化痛点 | 把共同步骤写进 Pro Pack，提高服务价格 |
| Pro 有订单 | 报价成立 | `$19 → $29`，增加下一模型更新承诺并继续卖 |
| 72 小时无任何付费页点击 | CTA / 人群错配 | 换高意图入口与服务报价；不要靠刷流量掩盖 |

### 可花预算

- 云 GPU 只在补关键硬件 benchmark 时使用，首轮硬上限 **$20**，按小时结账后立即关机。
- 不买广告、不买 Stars、不买垃圾外链、不付费群发。

## 7. 7–30 天：把一次爆款变成可复利资产

1. 可分享 URL：把 GPU、RAM、quant、ctx、reserve 编进链接，结果可一键分享。
2. 搜索落地页：`Qwen4 on 8GB`、`Qwen4 128K`、`Qwen4 on Mac`、`Qwen4 RX 6800`，全部指向真实可用配置。
3. 社区预设库：每个预设附硬件、runtime commit、量化、实际 token 数与提交者；未复现数据明确标识。
4. 新模型 watcher 每周保持运行，首发当天复用同一发布清单。
5. 服务常见需求每月回流成产品；目标是数字品与返佣占比逐月提高，而不是永远靠卖时间。

## 8. 明确不做

- 不做通用 AI 水文、KDP、POD 或另一个泛化聊天壳。
- 不用这台 `8GB VRAM + 14GiB RAM` 笔记本承接线上多用户推理。
- 不伪造 27B / Mac / 128K 实测，不把配置容量写成已填充上下文。
- 不提前关 Issue、不拿免费下载冒充收入、不自动批量发帖或私信。

**Aggressive 的含义：发布频率、报价、实测和分发都拉满；真实性和交付标准也拉满。**
