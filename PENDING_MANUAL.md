# 需要你本人点一下的事（2026-12-05）

## 1. Ko-fi：为什么全是 free

`ko-fi.com/s/2b17a6f6aa` 本身是 **Pay-What-You-Want，最低 $0**。买家选 $0 不是 bug，是商品设置允许的。免费引流没错，缺的是**付费档**。

两件事，10 分钟：

### A. 替换免费 Kit 文件（保持 $0+）

- 新文件：`/home/odeen/桌面/Qwen4_AutoTuner_Kit_v2.2.zip`
- Ko-fi → Shop → 编辑现有商品 → 替换数字文件
- 标题建议：`Qwen4 Local Auto-Tuner Kit v2.2 (Free / PWYW)`
- 说明里保留 “Free kit stays free”，并加一句 Pro Pack 的入口

### B. 新建 Pro Pack（$19 首发）

- 文件：`/home/odeen/桌面/Qwen4_Benchmark_Pro_Pack_v1.1.0.zip`
- 类型：Digital download
- 价格：`$19` 首发，72 小时后改 `$29`
- **不要**开 Pay-What-You-Want
- 标题/描述直接用 `AGGRESSIVE_COPY.md` 第 3 节
- 上架后把商品 URL 发给我，网站上的 Pro 卡片只差一行：
  `config.js` → `proPackCta.url` 填 URL，`enabled: true`

### C. 可选：给免费商品加“建议价”

Ko-fi 的 PWYW 如果支持 suggested price，填 `$5`；最低仍是 `$0`。不要因为有人选 $0 就取消免费档——免费档是流量入口，Pro 才是收入。

## 2. GitHub Issue #1 回复

已完成：2026-12-05 已在 Issue #1 回复实现说明。

## 3. 站点改动已部署

已提交 `70322d8` 并推送 `main`，GitHub Pages 构建完成。线上已包含 GoatCounter 事件、RunPod/OpenRouter 非返佣 disclosure、隐藏的 Pro 卡片。测试 8/8 通过，headless Chrome 0 报错。

## 4. 不要把免费下载当收入

Ko-fi 的 `sold` 数字包含 $0 领取。汇报收入只看 Ko-fi Payments / PayPal 实收。
